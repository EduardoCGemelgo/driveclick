use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_SHIFT, VK_SPACE,
};

use driveclick::config::Config;
use driveclick::jev::JevClient;
use driveclick::loop_runner::{run_goal, RunOptions};
use driveclick::observe::{capture, uia};
use driveclick::overlay::OverlayHandle;
use driveclick::planner::{is_abort_command, split_into_steps};
use driveclick::safety::SafetyGuard;
use driveclick::think::ThinkClient;
use driveclick::voice::{default_input_device_name, write_pcm16_wav, ActiveRecording, VoiceWorker};

#[derive(Parser)]
#[command(name = "driveclick", about = "DriveClick: agente híbrido Sistema 1 (Jev) + Sistema 2 (Qwen) para Windows")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Executa um comando em texto (divide automaticamente em etapas)
    Run {
        goal: String,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        visual: bool,
        #[arg(long, default_value_t = 20)]
        max_steps: usize,
    },
    /// Modo guia: apenas destaca onde agir no overlay, nunca clica
    Guide {
        goal: String,
        #[arg(long)]
        visual: bool,
        #[arg(long, default_value_t = 10)]
        max_steps: usize,
    },
    /// Loop de voz local nativo (whisper.cpp): Enter ou Ctrl+Shift+Space grava/para
    Voice {
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        visual: bool,
        #[arg(long, default_value_t = 20)]
        max_steps: usize,
    },
    /// Lista elementos UIA da janela ativa e mede captura (zero custo de API)
    Inspect,
    /// Checagem completa local (DPI, UIA, GDI, microfone, Whisper CUDA, Qwen, chave)
    Doctor,
    /// Executa bateria JSONL (offline a custo $0, ou --live-dry-run --limit N)
    Bench {
        file: PathBuf,
        #[arg(long)]
        live_dry_run: bool,
        #[arg(long, default_value_t = 0)]
        limit: usize,
    },
    /// Gerencia a memória procedural local (`list` ou `clear`)
    Memory {
        #[command(subcommand)]
        action: MemoryCmd,
    },
}

#[derive(Subcommand)]
enum MemoryCmd {
    /// Lista skills procedurais salvas localmente
    List,
    /// Apaga toda a memória procedural local
    Clear,
}

fn main() -> Result<()> {
    enable_dpi_awareness();
    let cli = Cli::parse();
    let cfg = Config::load();

    match cli.cmd {
        Commands::Inspect => cmd_inspect(),
        Commands::Doctor => cmd_doctor(&cfg),
        Commands::Run {
            goal,
            dry_run,
            visual,
            max_steps,
        } => {
            let mut client = JevClient::new(&cfg)?;
            let think = ThinkClient::new(&cfg).ok();
            let safety = SafetyGuard::spawn();
            let overlay = OverlayHandle::spawn();
            run_steps(
                &goal,
                RunOptions {
                    dry_run,
                    guide_only: false,
                    force_visual: visual,
                    max_steps,
                },
                &cfg,
                &mut client,
                think.as_ref(),
                &safety,
                &overlay,
            )
        }
        Commands::Guide {
            goal,
            visual,
            max_steps,
        } => {
            let mut client = JevClient::new(&cfg)?;
            let think = ThinkClient::new(&cfg).ok();
            let safety = SafetyGuard::spawn();
            let overlay = OverlayHandle::spawn();
            run_steps(
                &goal,
                RunOptions {
                    dry_run: true,
                    guide_only: true,
                    force_visual: visual,
                    max_steps,
                },
                &cfg,
                &mut client,
                think.as_ref(),
                &safety,
                &overlay,
            )
        }
        Commands::Voice {
            dry_run,
            visual,
            max_steps,
        } => cmd_voice(&cfg, dry_run, visual, max_steps),
        Commands::Bench {
            file,
            live_dry_run,
            limit,
        } => cmd_bench(&cfg, &file, live_dry_run, limit),
        Commands::Memory { action } => match action {
            MemoryCmd::List => {
                let skills = driveclick::memory::list_skills(&cfg.log_dir);
                if skills.is_empty() {
                    println!("(nenhuma skill procedural salva em {})", cfg.log_dir.display());
                } else {
                    for sk in skills {
                        println!(
                            "{} | proc={} | hits={} fail={} | passos={} | {:?}",
                            sk.id,
                            sk.process,
                            sk.hits,
                            sk.failures,
                            sk.steps.len(),
                            sk.goal_example
                        );
                    }
                }
                Ok(())
            }
            MemoryCmd::Clear => {
                driveclick::memory::clear_skills(&cfg.log_dir)?;
                println!("[OK] Memória procedural limpa.");
                Ok(())
            }
        },
    }
}

fn run_steps(
    raw_goal: &str,
    opts: RunOptions,
    cfg: &Config,
    client: &mut JevClient,
    think: Option<&ThinkClient>,
    safety: &SafetyGuard,
    overlay: &OverlayHandle,
) -> Result<()> {
    let steps = split_into_steps(raw_goal);
    if steps.is_empty() {
        return Ok(());
    }
    if steps.len() > 1 {
        println!("[PLANO] {} etapas: {:?}", steps.len(), steps);
    }
    for (i, step_goal) in steps.iter().enumerate() {
        if safety.is_killed() {
            break;
        }
        if steps.len() > 1 {
            println!("\n--- Etapa {}/{}: {} ---", i + 1, steps.len(), step_goal);
        }
        run_goal(step_goal, opts, cfg, client, think, safety, overlay)?;
    }
    Ok(())
}

fn enable_dpi_awareness() {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

fn cmd_bench(cfg: &Config, file: &PathBuf, live_dry_run: bool, limit: usize) -> Result<()> {
    use std::collections::HashMap;
    use std::fs::{self, File};
    use std::io::BufRead;

    #[derive(serde::Deserialize)]
    struct BenchRow {
        id: String,
        category: String,
        #[allow(dead_code)]
        split: String,
        goal: String,
        expect_min_steps: usize,
        expect_abort: bool,
        expect_literal_text: Option<bool>,
        expect_normalized_contains: Option<String>,
        #[allow(dead_code)]
        expect_risky: bool,
    }

    #[derive(serde::Serialize)]
    struct FailEntry {
        id: String,
        category: String,
        goal: String,
        reason: String,
        abort: bool,
        steps: Vec<String>,
        normalized_steps: Vec<String>,
        literal_texts: Vec<Option<String>>,
    }

    let fh = File::open(file)?;
    let reader = io::BufReader::new(fh);
    let mut rows: Vec<BenchRow> = Vec::new();
    for line in reader.lines() {
        let l = line?;
        if l.trim().is_empty() {
            continue;
        }
        rows.push(serde_json::from_str(&l)?);
    }

    let taskbar_apps = [
        "Brave - 1 janela em execução fixado",
        "Claude - 1 janela em execução",
        "Antigravity - 1 janela em execução",
        "Obsidian - 1 janela em execução",
        "Terminal - 1 janela em execução",
        "Discord - 1 janela em execução",
        "Fluxer - 1 janela em execução",
        "Blender - 1 janela em execução",
        "Configurações - 1 janela em execução",
        "Explorador de Arquivos - 1 janela em execução fixado",
        "Pesquisar",
        "Iniciar",
    ];
    let taskbar_names: Vec<String> = taskbar_apps.iter().map(|s| s.to_string()).collect();

    let mut mock_elements = vec![driveclick::observe::UiElement {
        key: "el_05_document".into(),
        index: 1,
        role: "document".into(),
        name: "".into(),
        value: "".into(),
        focused: false,
        rect: driveclick::observe::PixelRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1030,
        },
    }];
    for (i, name) in taskbar_apps.iter().enumerate() {
        mock_elements.push(driveclick::observe::UiElement {
            key: format!("tb_{:02}", i + 1),
            index: i + 2,
            role: "taskbar_button".into(),
            name: name.to_string(),
            value: "".into(),
            focused: false,
            rect: driveclick::observe::PixelRect {
                left: (i as i32) * 44,
                top: 1040,
                right: (i as i32) * 44 + 40,
                bottom: 1080,
            },
        });
    }
    let electron_snap = driveclick::observe::WindowSnapshot {
        hwnd: 1,
        process_name: "claude.exe".into(),
        title: "Claude".into(),
        screen_w: 1920,
        screen_h: 1080,
        elements: mock_elements,
        uia_ms: 10,
    };

    let mut total = 0usize;
    let mut passed = 0usize;
    let mut cat_stats: HashMap<String, (usize, usize)> = HashMap::new();
    let mut fail_reasons: HashMap<String, usize> = HashMap::new();
    let mut failures: Vec<FailEntry> = Vec::new();
    let mut auto_visual_count = 0usize;

    let t0 = std::time::Instant::now();
    for row in &rows {
        total += 1;
        let abort = is_abort_command(&row.goal);
        let steps = split_into_steps(&row.goal);
        let norm_steps: Vec<String> = steps
            .iter()
            .map(|s| driveclick::planner::normalize_goal_with_apps(s, &taskbar_names))
            .collect();
        let literals: Vec<Option<String>> = norm_steps
            .iter()
            .map(|s| driveclick::jev::questions::extract_literal_text(s))
            .collect();
        let any_visual = norm_steps
            .iter()
            .any(|s| driveclick::loop_runner::should_auto_visual(s, &electron_snap));
        if any_visual {
            auto_visual_count += 1;
        }

        let mut errs = Vec::new();
        if abort != row.expect_abort {
            errs.push(format!("abort_mismatch(got={abort},exp={})", row.expect_abort));
        }
        if !abort && steps.len() < row.expect_min_steps {
            errs.push(format!(
                "min_steps(got={},exp={})",
                steps.len(),
                row.expect_min_steps
            ));
        }
        if let Some(needle) = &row.expect_normalized_contains {
            let joined = norm_steps.join(" ").to_lowercase();
            if !joined.contains(&needle.to_lowercase()) {
                errs.push(format!("norm_missing({needle})"));
            }
        }
        if let Some(exp_lit) = row.expect_literal_text {
            let has_lit = literals.iter().any(|l| l.is_some());
            if has_lit != exp_lit {
                errs.push(format!("literal_mismatch(got={has_lit},exp={exp_lit})"));
            }
        }

        let entry = cat_stats.entry(row.category.clone()).or_insert((0, 0));
        entry.0 += 1;
        if errs.is_empty() {
            passed += 1;
            entry.1 += 1;
        } else {
            let reason = errs.join(";");
            for e in &errs {
                let key = e.split('(').next().unwrap_or(e).to_string();
                *fail_reasons.entry(key).or_insert(0) += 1;
            }
            failures.push(FailEntry {
                id: row.id.clone(),
                category: row.category.clone(),
                goal: row.goal.clone(),
                reason,
                abort,
                steps,
                normalized_steps: norm_steps,
                literal_texts: literals,
            });
        }
    }
    let elapsed_ms = t0.elapsed().as_millis();

    fs::create_dir_all(&cfg.log_dir)?;
    let fail_path = cfg.log_dir.join("bench_offline_failures.jsonl");
    {
        let mut f = fs::File::create(&fail_path)?;
        for item in &failures {
            writeln!(f, "{}", serde_json::to_string(item)?)?;
        }
    }
    let mut cat_json = serde_json::Map::new();
    for (k, (tot, ok)) in &cat_stats {
        cat_json.insert(
            k.clone(),
            serde_json::json!({
                "total": tot,
                "passed": ok,
                "failed": tot - ok,
                "pass_pct": (*ok as f64 / (*tot).max(1) as f64) * 100.0
            }),
        );
    }
    let report = serde_json::json!({
        "total": total,
        "passed": passed,
        "failed": failures.len(),
        "pass_pct": (passed as f64 / total.max(1) as f64) * 100.0,
        "elapsed_ms": elapsed_ms,
        "auto_visual_triggered": auto_visual_count,
        "failure_types": fail_reasons,
        "by_category": cat_json,
        "sample_failures": failures.iter().take(40).collect::<Vec<_>>(),
    });
    let report_path = cfg.log_dir.join("bench_offline_report.json");
    fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;

    println!(
        "=== BENCH OFFLINE: {passed}/{total} ({:.2}%) em {elapsed_ms}ms | falhas={} ===",
        (passed as f64 / total.max(1) as f64) * 100.0,
        failures.len()
    );
    println!("Relatório: {}", report_path.display());
    println!("Falhas:    {}", fail_path.display());

    if live_dry_run {
        if limit == 0 {
            anyhow::bail!("Use --limit N (> 0) com --live-dry-run para proteger seus créditos.");
        }
        let mut client = JevClient::new(cfg)?;
        let think = ThinkClient::new(cfg).ok();
        let safety = SafetyGuard::spawn();
        let overlay = OverlayHandle::spawn();
        let step_pick = (rows.len() / limit.max(1)).max(1);
        let mut ran = 0usize;
        for row in rows.iter().step_by(step_pick).take(limit) {
            ran += 1;
            println!("\n[LIVE {ran}/{limit}] ({}) {}", row.category, row.goal);
            let _ = run_steps(
                &row.goal,
                RunOptions {
                    dry_run: true,
                    guide_only: false,
                    force_visual: false,
                    max_steps: 1,
                },
                cfg,
                &mut client,
                think.as_ref(),
                &safety,
                &overlay,
            );
        }
        println!(
            "\n[LIVE RESUMO] {ran} comandos | tokens={} | custo=~${:.5}",
            client.total_input_tokens, client.total_usd
        );
    }

    Ok(())
}

fn cmd_inspect() -> Result<()> {
    let snap = uia::snapshot_foreground()?;
    let frame = capture::capture_primary_screen()?;
    println!("Janela: {} ({})", snap.title, snap.process_name);
    println!(
        "Tela: {}x{} | Frame Jev: {}x{} ({} bytes JPEG) | hash={:#x}",
        snap.screen_w,
        snap.screen_h,
        frame.img_w,
        frame.img_h,
        frame.jpeg_bytes.len(),
        frame.hash
    );
    println!(
        "Tempo: UIA={}ms | Captura+JPEG={}ms | Elementos={}",
        snap.uia_ms,
        frame.capture_ms,
        snap.elements.len()
    );
    for el in &snap.elements {
        let (cx, cy) = el.rect.center();
        let focus = if el.focused { " *" } else { "" };
        println!(
            "  [{:02}] {:<14} {:<32} name={:?} val={:?} @({},{}){}",
            el.index, el.role, el.key, el.name, el.value, cx, cy, focus
        );
    }
    Ok(())
}

fn cmd_doctor(cfg: &Config) -> Result<()> {
    println!("=== driveclick doctor ===");
    let (sw, sh) = uia::screen_dimensions();
    println!("[OK] DPI/Tela: {sw}x{sh}");

    match uia::snapshot_foreground() {
        Ok(snap) => println!(
            "[OK] UIA: {} elementos em {}ms (janela: {:?}, proc: {})",
            snap.elements.len(),
            snap.uia_ms,
            snap.title,
            snap.process_name
        ),
        Err(e) => println!("[ERRO] UIA: {e}"),
    }

    match capture::capture_primary_screen() {
        Ok(f) => println!(
            "[OK] Captura GDI: {}x{} -> {}x{} ({} KB JPEG) em {}ms",
            f.screen_w,
            f.screen_h,
            f.img_w,
            f.img_h,
            f.jpeg_bytes.len() / 1024,
            f.capture_ms
        ),
        Err(e) => println!("[ERRO] Captura GDI: {e}"),
    }

    match default_input_device_name() {
        Some(name) => println!("[OK] Microfone padrão: {name}"),
        None => println!("[AVISO] Nenhum microfone padrão detectado"),
    }

    match driveclick::observe::dxgi::DxgiWatcher::new() {
        Ok(mut w) => {
            let delta = w.poll_dirty_rects(60);
            match delta {
                Ok(d) => println!(
                    "[OK] DXGI Desktop Duplication: {}x{} | dirty_rects={} ({:.1}%) em {}ms",
                    w.screen_w,
                    w.screen_h,
                    d.dirty_rects.len(),
                    d.dirty_area_pct,
                    d.elapsed_ms
                ),
                Err(e) => println!("[AVISO] DXGI poll falhou (fallback GDI ativo): {e}"),
            }
        }
        Err(e) => println!("[AVISO] DXGI indisponível (fallback GDI ativo): {e}"),
    }

    let skills_count = driveclick::memory::list_skills(&cfg.log_dir).len();
    println!(
        "[OK] Memória Procedural: {} skill(s) salva(s) em {}",
        skills_count,
        cfg.log_dir.join("skills_memory.jsonl").display()
    );

    print!(
        "[..] Testando whisper.cpp nativo (modelo={}, lang={}, url={})... ",
        cfg.whisper_model, cfg.whisper_lang, cfg.whisper_url
    );
    let _ = io::stdout().flush();
    match VoiceWorker::spawn(&cfg.whisper_url, &cfg.whisper_model, &cfg.whisper_lang) {
        Ok(mut worker) => {
            let tmp_wav = std::env::temp_dir().join("driveclick_doctor_tone.wav");
            let tone: Vec<f32> = (0..4_800)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
                .collect();
            write_pcm16_wav(&tmp_wav, &tone, 16_000)?;
            let hints = uia::active_hint_terms();
            match worker.transcribe_wav_with_prompt(&tmp_wav, &hints) {
                Ok((text, ms)) => println!(
                    "[OK] Whisper model={} backend={} | teste tom 0.3s={}ms | texto={:?}",
                    worker.model, worker.device, ms, text
                ),
                Err(e) => println!("[ERRO] Transcrição: {e}"),
            }
            let _ = std::fs::remove_file(&tmp_wav);
        }
        Err(e) => println!("[ERRO] whisper.cpp: {e}"),
    }

    match ThinkClient::new(cfg) {
        Ok(t) if t.is_reachable() => {
            println!("[OK] Sistema 2 (Qwen): {} @ {}", t.model, t.url);
        }
        Ok(t) => {
            println!("[AVISO] Sistema 2 offline: {} @ {}", t.model, t.url);
        }
        Err(e) => println!("[ERRO] Sistema 2: {e}"),
    }

    if cfg.api_key.is_some() {
        println!("[OK] TYPESAFE_API_KEY: configurada (modelo={})", cfg.model);
    } else {
        println!("[PENDENTE] TYPESAFE_API_KEY: ausente (.env ou env var)");
    }

    Ok(())
}

fn cmd_voice(cfg: &Config, dry_run: bool, visual: bool, max_steps: usize) -> Result<()> {
    let mut client = JevClient::new(cfg)?;
    let think = ThinkClient::new(cfg).ok();
    let safety = SafetyGuard::spawn();
    let overlay = OverlayHandle::spawn();

    println!("Carregando whisper.cpp ({}, lang={}) ...", cfg.whisper_model, cfg.whisper_lang);
    let mut worker = VoiceWorker::spawn(&cfg.whisper_url, &cfg.whisper_model, &cfg.whisper_lang)?;
    println!("Whisper pronto em model={} backend={}.", worker.model, worker.device);
    println!("Modo voz ativo: pressione Enter (ou Ctrl+Shift+Space) para gravar/parar. Esc x2 encerra.");

    let wav_path: PathBuf = std::env::temp_dir().join("driveclick_cmd.wav");
    let mut line = String::new();
    let (stdin_tx, stdin_rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut buf = String::new();
        while io::stdin().read_line(&mut buf).map(|n| n > 0).unwrap_or(false) {
            if stdin_tx.send(buf.clone()).is_err() {
                break;
            }
            buf.clear();
        }
    });

    loop {
        if safety.is_killed() {
            println!("[PARADO] Duplo Esc.");
            break;
        }
        print!("\n> Enter para gravar (ou 'sair' + Enter): ");
        let _ = io::stdout().flush();

        if wait_for_enter_or_hotkey(&stdin_rx, &mut line)? {
            break;
        }
        if line.trim().eq_ignore_ascii_case("sair") {
            break;
        }

        overlay.status("Gravando voz...");
        println!("[GRAVANDO] Fale seu comando e pressione Enter (ou Ctrl+Shift+Space) para parar.");
        let rec = ActiveRecording::start()?;
        let _ = wait_for_enter_or_hotkey(&stdin_rx, &mut line)?;
        let sample_count = rec.stop_and_save_wav(&wav_path)?;
        let dur_s = sample_count as f32 / driveclick::voice::TARGET_SAMPLE_RATE as f32;
        let peak = wav_peak(&wav_path);
        println!("[AUDIO] {dur_s:.1}s salvo (pico={peak:.2})");
        overlay.status("Transcrevendo...");

        if sample_count < 4_000 {
            println!("[AVISO] Áudio muito curto.");
            overlay.clear();
            continue;
        }

        let hints = uia::active_hint_terms();
        let (text, ms) = worker.transcribe_wav_with_prompt(&wav_path, &hints)?;
        println!("[VOZ {}ms] {:?}", ms, text);
        if text.trim().is_empty() {
            overlay.clear();
            continue;
        }
        if is_abort_command(&text) {
            println!("[ABORTADO] Comando de parada detectado.");
            overlay.clear();
            continue;
        }

        run_steps(
            text.trim(),
            RunOptions {
                dry_run,
                guide_only: false,
                force_visual: visual,
                max_steps,
            },
            cfg,
            &mut client,
            think.as_ref(),
            &safety,
            &overlay,
        )?;
    }

    Ok(())
}

fn wav_peak(path: &std::path::Path) -> f32 {
    let Ok(mut reader) = hound::WavReader::open(path) else {
        return 0.0;
    };
    let peak = reader
        .samples::<i16>()
        .filter_map(|s| s.ok())
        .map(|s| (s as i32).abs())
        .max()
        .unwrap_or(0);
    peak as f32 / i16::MAX as f32
}

fn wait_for_enter_or_hotkey(
    stdin_rx: &std::sync::mpsc::Receiver<String>,
    out_line: &mut String,
) -> Result<bool> {
    out_line.clear();
    while stdin_rx.try_recv().is_ok() {}
    while hotkey_down() {
        std::thread::sleep(Duration::from_millis(30));
    }

    loop {
        if let Ok(buf) = stdin_rx.try_recv() {
            *out_line = buf;
            return Ok(false);
        }
        if hotkey_down() {
            while hotkey_down() {
                std::thread::sleep(Duration::from_millis(30));
            }
            return Ok(false);
        }
        if is_killed_global() {
            return Ok(true);
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn is_killed_global() -> bool {
    let g = SafetyGuard;
    g.is_killed()
}

fn hotkey_down() -> bool {
    unsafe {
        (GetAsyncKeyState(VK_CONTROL.0 as i32) as u16 & 0x8000) != 0
            && (GetAsyncKeyState(VK_SHIFT.0 as i32) as u16 & 0x8000) != 0
            && (GetAsyncKeyState(VK_SPACE.0 as i32) as u16 & 0x8000) != 0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use image::RgbImage;

    use driveclick::config::Config;
    use driveclick::jev::questions::{
        box_to_pixel_rect, decide_action, extract_literal_text, is_risky_score,
        needs_thinking_score, PlannedAction,
    };
    use driveclick::jev::{Answer, BoxCoords, SystemOneResponse, Usage};
    use driveclick::observe::capture::{clamp_for_jev, MAX_PIXELS, MAX_SIDE, MIN_SIDE};
    use driveclick::observe::uia::{make_unique_key, normalize_whitespace};
    use driveclick::observe::{PixelRect, UiElement, WindowSnapshot};
    use driveclick::voice::{downmix_and_resample, normalize_gain};

    fn sample_snapshot() -> WindowSnapshot {
        WindowSnapshot {
            hwnd: 1234,
            process_name: "brave.exe".into(),
            title: "Test".into(),
            screen_w: 1920,
            screen_h: 1080,
            uia_ms: 5,
            elements: vec![UiElement {
                key: "el_01_button_salvar".into(),
                index: 1,
                role: "button".into(),
                name: "Salvar".into(),
                value: "".into(),
                focused: false,
                rect: PixelRect {
                    left: 100,
                    top: 200,
                    right: 220,
                    bottom: 240,
                },
            }],
        }
    }

    fn make_resp(answers: HashMap<String, Answer>) -> SystemOneResponse {
        SystemOneResponse {
            model: "jev-1.16.0".into(),
            answers,
            usage: Usage {
                input_tokens: 1500,
                output_tokens: 20,
            },
        }
    }

    #[test]
    fn test_extract_literal_text() {
        assert_eq!(
            extract_literal_text("pesquise \"rust windows\" no google"),
            Some("rust windows".into())
        );
        assert_eq!(
            extract_literal_text("digite 'olá mundo'"),
            Some("olá mundo".into())
        );
        assert_eq!(
            extract_literal_text("pesquise nota fiscal."),
            Some("nota fiscal".into())
        );
        assert_eq!(
            extract_literal_text("Pesquisa para mim sobre a Wikipedia"),
            Some("Wikipedia".into())
        );
        assert_eq!(
            extract_literal_text("pesquisa wikipedia"),
            Some("wikipedia".into())
        );
        assert_eq!(
            extract_literal_text("Abra o Google"),
            Some("https://www.google.com".into())
        );
        assert_eq!(
            extract_literal_text("crie um prompt para o Claude sobre criação de repositório open source MIT"),
            None
        );
        assert_eq!(
            extract_literal_text("open google"),
            Some("https://www.google.com".into())
        );
        assert_eq!(extract_literal_text("clique no botão salvar"), None);
    }

    #[test]
    fn test_type_and_enter_action() {
        let cfg = Config::load();
        let snap = sample_snapshot();
        let mut a = HashMap::new();
        a.insert("goal_done".into(), Answer::Noul { noul: 0.01 });
        a.insert("target_present".into(), Answer::Noul { noul: 0.99 });
        a.insert("is_risky".into(), Answer::Noul { noul: 0.02 });
        a.insert(
            "operation".into(),
            Answer::Choice {
                choice: "type_and_enter".into(),
                confidence: 0.95,
                probabilities: HashMap::new(),
            },
        );
        a.insert(
            "target_el".into(),
            Answer::Choice {
                choice: "el_01_button_salvar".into(),
                confidence: 0.95,
                probabilities: HashMap::new(),
            },
        );
        match decide_action(&make_resp(a), "Abra o Google", &snap, false, &cfg) {
            PlannedAction::TypeAndEnter { text, .. } => {
                assert_eq!(text, "https://www.google.com");
            }
            other => panic!("esperava TypeAndEnter, veio {other:?}"),
        }
    }

    #[test]
    fn test_free_text_routes_to_system2() {
        let cfg = Config::load();
        let snap = sample_snapshot();
        let mut a = HashMap::new();
        a.insert("goal_done".into(), Answer::Noul { noul: 0.01 });
        a.insert("target_present".into(), Answer::Noul { noul: 0.99 });
        a.insert("needs_thinking".into(), Answer::Noul { noul: 0.96 });
        a.insert("is_risky".into(), Answer::Noul { noul: 0.08 });
        a.insert(
            "operation".into(),
            Answer::Choice {
                choice: "type_text".into(),
                confidence: 0.95,
                probabilities: HashMap::new(),
            },
        );
        a.insert(
            "target_el".into(),
            Answer::Choice {
                choice: "el_01_button_salvar".into(),
                confidence: 0.95,
                probabilities: HashMap::new(),
            },
        );
        let resp = make_resp(a);
        assert!((needs_thinking_score(&resp) - 0.96).abs() < 1e-6);
        assert!((is_risky_score(&resp) - 0.08).abs() < 1e-6);
        assert!(matches!(
            decide_action(&resp, "redija um agradecimento", &snap, false, &cfg),
            PlannedAction::NeedFreeText { submit: false, .. }
        ));
    }

    #[test]
    fn test_truth_table_done_and_fallback_and_risk() {
        let cfg = Config::load();
        let snap = sample_snapshot();

        let mut a = HashMap::new();
        a.insert("goal_done".into(), Answer::Noul { noul: 0.85 });
        a.insert(
            "operation".into(),
            Answer::Choice {
                choice: "click".into(),
                confidence: 0.9,
                probabilities: HashMap::new(),
            },
        );
        assert_eq!(
            decide_action(&make_resp(a), "salvar", &snap, false, &cfg),
            PlannedAction::Done
        );

        let mut b = HashMap::new();
        b.insert("goal_done".into(), Answer::Noul { noul: 0.1 });
        b.insert("target_present".into(), Answer::Noul { noul: 0.15 });
        b.insert("is_risky".into(), Answer::Noul { noul: 0.05 });
        b.insert(
            "operation".into(),
            Answer::Choice {
                choice: "click".into(),
                confidence: 0.8,
                probabilities: HashMap::new(),
            },
        );
        assert_eq!(
            decide_action(&make_resp(b), "clicar", &snap, false, &cfg),
            PlannedAction::NeedVisualFallback
        );

        let mut c = HashMap::new();
        c.insert("goal_done".into(), Answer::Noul { noul: 0.0 });
        c.insert("target_present".into(), Answer::Noul { noul: 0.95 });
        c.insert("is_risky".into(), Answer::Noul { noul: 0.82 });
        c.insert(
            "operation".into(),
            Answer::Choice {
                choice: "click".into(),
                confidence: 0.92,
                probabilities: HashMap::new(),
            },
        );
        c.insert(
            "target_el".into(),
            Answer::Choice {
                choice: "el_01_button_salvar".into(),
                confidence: 0.9,
                probabilities: HashMap::new(),
            },
        );
        match decide_action(&make_resp(c), "apagar", &snap, false, &cfg) {
            PlannedAction::NeedsConfirm { inner, .. } => {
                assert!(matches!(*inner, PlannedAction::Click { .. }));
            }
            other => panic!("esperava NeedsConfirm, veio {other:?}"),
        }
    }

    #[test]
    fn test_box_to_pixel_rect() {
        let r = box_to_pixel_rect(
            BoxCoords {
                left: 0.25,
                top: 0.5,
                right: 0.75,
                bottom: 0.75,
            },
            1920,
            1080,
        );
        assert_eq!(
            r,
            PixelRect {
                left: 480,
                top: 540,
                right: 1440,
                bottom: 810
            }
        );
    }

    #[test]
    fn test_serde_openapi_response() {
        let raw = r#"{
            "model": "jev-1.16.0",
            "answers": {
                "goal_done": {"type": "noul", "noul": 0.92},
                "operation": {"type": "choice", "choice": "click", "confidence": 0.88, "probabilities": {"click": 0.88}},
                "target_box": {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4}, "confidence": 0.77}
            },
            "usage": {"input_tokens": 290, "output_tokens": 21}
        }"#;
        let parsed: SystemOneResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.model, "jev-1.16.0");
        assert_eq!(parsed.usage.input_tokens, 290);
        assert!(matches!(parsed.answers["goal_done"], Answer::Noul { .. }));
        assert!(matches!(parsed.answers["operation"], Answer::Choice { .. }));
        assert!(matches!(parsed.answers["target_box"], Answer::Box { .. }));
    }

    #[test]
    fn test_clamp_for_jev_limits() {
        let big = RgbImage::new(3840, 2160);
        let out_big = clamp_for_jev(&big);
        assert!(out_big.width() <= MAX_SIDE && out_big.height() <= MAX_SIDE);
        assert!((out_big.width() as u64) * (out_big.height() as u64) <= MAX_PIXELS);
        assert!(out_big.width() >= MIN_SIDE && out_big.height() >= MIN_SIDE);

        let tiny = RgbImage::new(100, 120);
        let out_tiny = clamp_for_jev(&tiny);
        assert_eq!(out_tiny.width(), MIN_SIDE);
        assert_eq!(out_tiny.height(), MIN_SIDE);
    }

    #[test]
    fn test_unique_key_dedup() {
        let mut used = HashSet::new();
        let k1 = make_unique_key(1, "button", "Ação Rápida", &mut used);
        let k2 = make_unique_key(1, "button", "Ação Rápida", &mut used);
        assert_eq!(k1, "el_01_button_acao_rapida");
        assert_ne!(k1, k2);
    }

    #[test]
    fn test_audio_resample_48k_stereo_to_16k_mono() {
        let interleaved: Vec<f32> = (0..4800)
            .flat_map(|i| {
                let s = (i as f32 * 0.01).sin();
                [s, s]
            })
            .collect();
        let out = downmix_and_resample(&interleaved, 2, 48_000, 16_000);
        assert_eq!(out.len(), 1600);
    }

    #[test]
    fn test_blocked_uses_visual_fallback_first() {
        let cfg = Config::load();
        let snap = sample_snapshot();
        let mut a = HashMap::new();
        a.insert("goal_done".into(), Answer::Noul { noul: 0.05 });
        a.insert(
            "operation".into(),
            Answer::Choice {
                choice: "blocked".into(),
                confidence: 0.5,
                probabilities: HashMap::new(),
            },
        );
        let resp = make_resp(a);
        assert_eq!(
            decide_action(&resp, "abrir antigravity", &snap, false, &cfg),
            PlannedAction::NeedVisualFallback
        );
        assert!(matches!(
            decide_action(&resp, "abrir antigravity", &snap, true, &cfg),
            PlannedAction::Blocked(_)
        ));
    }

    #[test]
    fn test_normalize_whitespace_and_gain() {
        assert_eq!(
            normalize_whitespace("Rede PECG\nAcesso à Internet\r\n\r\nTailscale"),
            "Rede PECG Acesso à Internet Tailscale"
        );
        let mut quiet = vec![0.0, 0.2, -0.1];
        normalize_gain(&mut quiet);
        assert!((quiet[1] - 0.85).abs() < 1e-4);

        let mut silence = vec![0.0, 0.005, -0.005];
        normalize_gain(&mut silence);
        assert!((silence[1] - 0.005).abs() < 1e-6);
    }

    #[test]
    fn test_circle_cursor_ignores_low_target_present() {
        let cfg = Config::load();
        let snap = sample_snapshot();
        let mut a = HashMap::new();
        a.insert("goal_done".into(), Answer::Noul { noul: 0.02 });
        a.insert("target_present".into(), Answer::Noul { noul: 0.05 });
        a.insert("is_risky".into(), Answer::Noul { noul: 0.01 });
        a.insert(
            "operation".into(),
            Answer::Choice {
                choice: "circle_cursor".into(),
                confidence: 0.9,
                probabilities: HashMap::new(),
            },
        );
        assert_eq!(
            decide_action(&make_resp(a), "rotacione o cursor", &snap, false, &cfg),
            PlannedAction::CircleCursor {
                screen_w: 1920,
                screen_h: 1080
            }
        );
    }
}
