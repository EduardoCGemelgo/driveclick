#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::VecDeque;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Vec2,
};
use windows::core::w;
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_SHIFT, VK_SPACE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
};

use driveclick::config::{find_project_root, Config};
use driveclick::episodes;
use driveclick::jev::JevClient;
use driveclick::loop_runner::{run_goal_with_events, RunOptions, RunnerEvent};
use driveclick::observe::uia;
use driveclick::overlay::OverlayHandle;
use driveclick::planner::{is_abort_command, normalize_goal_with_apps, split_into_steps};
use driveclick::safety::SafetyGuard;
use driveclick::think::ThinkClient;
use driveclick::voice::{ContinuousListener, VoiceWorker};

const BAR_W: f32 = 520.0;
const BAR_H_COMPACT: f32 = 50.0;
const BAR_H_EXPANDED: f32 = 84.0;
const WINDOW_TITLE: &str = "DriveClick";

// Glassy dark capsule palette (Operate mode: high contrast, quiet chrome).
const BG_CAPSULE: Color32 = Color32::from_rgba_premultiplied(16, 19, 26, 244);
const BG_SURFACE: Color32 = Color32::from_rgb(27, 32, 44);
const BG_HOVER: Color32 = Color32::from_rgb(38, 45, 61);
const BG_ACTIVE_GUIDE: Color32 = Color32::from_rgb(21, 46, 56);
const BG_ACTIVE_ACT: Color32 = Color32::from_rgb(56, 39, 17);
const BORDER_IDLE: Color32 = Color32::from_rgb(48, 55, 70);
const DIVIDER: Color32 = Color32::from_rgb(35, 41, 54);
const CYAN: Color32 = Color32::from_rgb(34, 211, 238);
const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const RED: Color32 = Color32::from_rgb(239, 68, 68);
const GREEN: Color32 = Color32::from_rgb(52, 211, 153);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(243, 246, 250);
const TEXT_MUTED: Color32 = Color32::from_rgb(139, 149, 167);

#[derive(Debug, Clone, PartialEq, Eq)]
enum StepState {
    Queued,
    Running,
    Done,
    Failed,
}

#[derive(Debug, Clone)]
struct StepItem {
    text: String,
    state: StepState,
}

#[derive(Debug, Clone)]
struct SharedState {
    whisper_device: String,
    whisper_model: String,
    qwen_online: bool,
    qwen_model: String,
    status: String,
    transcript: String,
    steps: Vec<StepItem>,
    acting: bool,
    last_latency_ms: u128,
    total_usd: f64,
    last_episode_id: Option<String>,
    last_feedback: Option<i8>,
    error: Option<String>,
    guide_mode: bool,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            whisper_device: "...".to_string(),
            whisper_model: String::new(),
            qwen_online: false,
            qwen_model: String::new(),
            status: "Pronto".to_string(),
            transcript: String::new(),
            steps: Vec::new(),
            acting: false,
            last_latency_ms: 0,
            total_usd: 0.0,
            last_episode_id: None,
            last_feedback: None,
            error: None,
            guide_mode: true,
        }
    }
}

struct DriveClickApp {
    input_text: String,
    listening: bool,
    drawer_open: bool,
    current_h: f32,
    allow_capture: bool,
    listener: Option<ContinuousListener>,
    chunk_tx: mpsc::Sender<PathBuf>,
    step_queue: Arc<Mutex<VecDeque<usize>>>,
    step_wake_tx: mpsc::Sender<()>,
    state: Arc<Mutex<SharedState>>,
    live_level_bits: Arc<AtomicU32>,
    abort_flag: Arc<AtomicBool>,
    hotkey_toggle: Arc<AtomicBool>,
    capture_excluded: bool,
    cfg: Config,
    safety: Arc<SafetyGuard>,
    qwen_child: Arc<Mutex<Option<Child>>>,
    whisper_child: Arc<Mutex<Option<Child>>>,
}

impl Drop for DriveClickApp {
    fn drop(&mut self) {
        kill_child_slot(&self.qwen_child);
        kill_child_slot(&self.whisper_child);
    }
}

fn kill_child_slot(slot: &Arc<Mutex<Option<Child>>>) {
    if let Ok(mut guard) = slot.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl DriveClickApp {
    fn new(cc: &eframe::CreationContext<'_>, allow_capture: bool) -> Self {
        let cfg = Config::load();
        let needs_key = !cfg.is_custom_system1() && cfg.system1_api_key.is_none();
        let state = Arc::new(Mutex::new(SharedState {
            qwen_model: cfg.llm_model.clone(),
            status: if !needs_key {
                "Iniciando Whisper...".to_string()
            } else {
                "Sem TYPESAFE_API_KEY".to_string()
            },
            error: if needs_key {
                Some("Configure TYPESAFE_API_KEY no .env".to_string())
            } else {
                None
            },
            ..SharedState::default()
        }));

        let live_level_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let abort_flag = Arc::new(AtomicBool::new(false));
        let hotkey_toggle = Arc::new(AtomicBool::new(false));
        let safety = Arc::new(SafetyGuard::spawn());
        let overlay = Arc::new(OverlayHandle::spawn());

        let (chunk_tx, chunk_rx) = mpsc::channel::<PathBuf>();
        let (step_wake_tx, step_wake_rx) = mpsc::channel::<()>();
        let step_queue: Arc<Mutex<VecDeque<usize>>> = Arc::new(Mutex::new(VecDeque::new()));
        let qwen_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let whisper_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

        // Probe System 1 + System 2 connectivity in background; auto-start local Hybrid-4B (11437)
        // or legacy llama-server (11435) if offline, and tear it down cleanly on Drop.
        {
            let st = Arc::clone(&state);
            let cfg_q = cfg.clone();
            let ctx = cc.egui_ctx.clone();
            let child_slot = Arc::clone(&qwen_child);
            thread::spawn(move || {
                let Ok(client) = ThinkClient::new(&cfg_q) else {
                    return;
                };
                if client.is_reachable() {
                    if let Ok(mut s) = st.lock() {
                        s.qwen_online = true;
                    }
                    ctx.request_repaint();
                    return;
                }

                let is_hybrid_local = cfg_q.llm_url.contains("127.0.0.1:11437")
                    || cfg_q.api_url.contains("127.0.0.1:11437");
                let is_llama_local = cfg_q.llm_url.contains("127.0.0.1:11435");

                let spawned = if is_hybrid_local {
                    let Some((py_exe, script_path, model_dir)) = find_local_hybrid_runtime() else {
                        return;
                    };
                    if let Ok(mut s) = st.lock() {
                        if !s.acting {
                            s.status = "Carregando Hybrid...".to_string();
                        }
                    }
                    ctx.request_repaint();
                    Command::new(&py_exe)
                        .arg(&script_path)
                        .args(["--model-dir"])
                        .arg(&model_dir)
                        .args(["--host", "127.0.0.1", "--port", "11437", "--load-in-4bit"])
                        .env("HF_HUB_OFFLINE", "1")
                        .env("TRANSFORMERS_OFFLINE", "1")
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .creation_flags(0x0800_0000)
                        .spawn()
                } else if is_llama_local {
                    let Some((llama_exe, model_path)) = find_local_qwen_runtime() else {
                        return;
                    };
                    Command::new(&llama_exe)
                        .arg("-m")
                        .arg(&model_path)
                        .args([
                            "--host",
                            "127.0.0.1",
                            "--port",
                            "11435",
                            "-ngl",
                            "99",
                            "-c",
                            "4096",
                            "--alias",
                            "qwen2.5:3b",
                        ])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .creation_flags(0x0800_0000)
                        .spawn()
                } else {
                    return;
                };

                let Ok(child) = spawned else {
                    if let Ok(mut s) = st.lock() {
                        s.error = Some("Falha ao iniciar servidor local (Hybrid/Qwen)".to_string());
                    }
                    ctx.request_repaint();
                    return;
                };
                if let Ok(mut guard) = child_slot.lock() {
                    *guard = Some(child);
                }
                let max_polls = if is_hybrid_local { 120 } else { 50 };
                for _ in 0..max_polls {
                    thread::sleep(Duration::from_millis(500));
                    if client.is_reachable() {
                        if let Ok(mut s) = st.lock() {
                            s.qwen_online = true;
                            if !s.acting && s.status == "Carregando Hybrid..." {
                                s.status = "Pronto".to_string();
                            }
                        }
                        ctx.request_repaint();
                        return;
                    }
                    let exited = child_slot
                        .lock()
                        .ok()
                        .and_then(|mut g| g.as_mut()?.try_wait().ok().flatten())
                        .is_some();
                    if exited {
                        if let Ok(mut s) = st.lock() {
                            s.error = Some("Servidor Hybrid/Qwen encerrou inesperadamente".to_string());
                        }
                        ctx.request_repaint();
                        return;
                    }
                }
            });
        }

        // Global hotkey watcher (Ctrl+Shift+Space).
        {
            let hk = Arc::clone(&hotkey_toggle);
            let ctx = cc.egui_ctx.clone();
            thread::spawn(move || {
                let mut was_down = false;
                loop {
                    let down = hotkey_down();
                    if down && !was_down {
                        hk.store(true, Ordering::SeqCst);
                        ctx.request_repaint();
                    }
                    was_down = down;
                    thread::sleep(Duration::from_millis(35));
                }
            });
        }

        // Persistent native whisper.cpp transcriber thread (zero Python).
        {
            let st = Arc::clone(&state);
            let queue = Arc::clone(&step_queue);
            let wake = step_wake_tx.clone();
            let abort = Arc::clone(&abort_flag);
            let whisper_url = cfg.whisper_url.clone();
            let whisper_model = cfg.whisper_model.clone();
            let whisper_lang = cfg.whisper_lang.clone();
            let w_slot = Arc::clone(&whisper_child);
            let ctx = cc.egui_ctx.clone();
            thread::spawn(move || {
                let mut worker = match VoiceWorker::spawn_with_child_slot(
                    &whisper_url,
                    &whisper_model,
                    &whisper_lang,
                    w_slot,
                ) {
                        Ok(w) => {
                            if let Ok(mut s) = st.lock() {
                                s.whisper_device = w.device.to_uppercase();
                                s.whisper_model = w.model.clone();
                                if s.error.is_none() {
                                    s.status = "Pronto".to_string();
                                }
                            }
                            ctx.request_repaint();
                            w
                        }
                        Err(e) => {
                            if let Ok(mut s) = st.lock() {
                                s.whisper_device = "ERR".to_string();
                                s.error = Some(format!("Whisper: {e}"));
                            }
                            ctx.request_repaint();
                            return;
                        }
                    };

                while let Ok(wav_path) = chunk_rx.recv() {
                    if let Ok(mut s) = st.lock() {
                        s.status = "Transcrevendo...".to_string();
                    }
                    ctx.request_repaint();

                    let hints = uia::active_hint_terms();
                    let res = worker.transcribe_wav_with_prompt(&wav_path, &hints);
                    let _ = std::fs::remove_file(&wav_path);

                    match res {
                        Ok((text, _ms)) => {
                            let clean = normalize_goal_with_apps(text.trim(), &hints);
                            let clean = clean.trim();
                            if clean.is_empty() {
                                if let Ok(mut s) = st.lock() {
                                    if !s.acting {
                                        s.status = "Ouvindo...".to_string();
                                    }
                                }
                                ctx.request_repaint();
                                continue;
                            }

                            if is_abort_command(clean) {
                                abort.store(true, Ordering::SeqCst);
                                if let Ok(mut q) = queue.lock() {
                                    q.clear();
                                }
                                if let Ok(mut s) = st.lock() {
                                    s.transcript = clean.to_string();
                                    s.status = "Interrompido por voz".to_string();
                                }
                                ctx.request_repaint();
                                continue;
                            }

                            let new_steps = split_into_steps(clean);
                            if !new_steps.is_empty() {
                                enqueue_steps(&st, &queue, &wake, clean, new_steps);
                            }
                            ctx.request_repaint();
                        }
                        Err(e) => {
                            if let Ok(mut s) = st.lock() {
                                s.error = Some(format!("{e}"));
                            }
                            ctx.request_repaint();
                        }
                    }
                }
            });
        }

        // Executor thread processing atomic steps sequentially with System 1 + System 2.
        {
            let st = Arc::clone(&state);
            let queue = Arc::clone(&step_queue);
            let abort = Arc::clone(&abort_flag);
            let cfg_exec = cfg.clone();
            let safety_exec = Arc::clone(&safety);
            let overlay_exec = Arc::clone(&overlay);
            let ctx = cc.egui_ctx.clone();
            thread::spawn(move || {
                let mut client_opt = JevClient::new(&cfg_exec).ok();
                let think_opt = ThinkClient::new(&cfg_exec).ok();
                while step_wake_rx.recv().is_ok() {
                    loop {
                        let next_idx = queue.lock().ok().and_then(|mut q| q.pop_front());
                        let Some(idx) = next_idx else {
                            break;
                        };
                        if abort.swap(false, Ordering::SeqCst) {
                            break;
                        }

                        let (goal_text, guide_mode) = {
                            let Ok(mut s) = st.lock() else {
                                break;
                            };
                            if idx >= s.steps.len() {
                                continue;
                            }
                            s.steps[idx].state = StepState::Running;
                            s.acting = true;
                            s.error = None;
                            (s.steps[idx].text.clone(), s.guide_mode)
                        };
                        ctx.request_repaint();

                        if client_opt.is_none() {
                            client_opt = JevClient::new(&cfg_exec).ok();
                        }
                        let Some(client) = client_opt.as_mut() else {
                            if let Ok(mut s) = st.lock() {
                                if idx < s.steps.len() {
                                    s.steps[idx].state = StepState::Failed;
                                }
                                s.acting = false;
                                s.error = Some("TYPESAFE_API_KEY ausente".to_string());
                            }
                            ctx.request_repaint();
                            continue;
                        };

                        let opts = RunOptions {
                            dry_run: guide_mode,
                            guide_only: guide_mode,
                            force_visual: false,
                            max_steps: 6,
                        };

                        let st_ev = Arc::clone(&st);
                        let ctx_ev = ctx.clone();
                        let abort_ev = Arc::clone(&abort);
                        let safety_ev = Arc::clone(&safety_exec);
                        let mut on_event = |ev: RunnerEvent| {
                            if abort_ev.load(Ordering::Relaxed) {
                                safety_ev.set_active(false);
                            }
                            if let Ok(mut s) = st_ev.lock() {
                                match ev {
                                    RunnerEvent::StepStatus(msg) => s.status = msg,
                                    RunnerEvent::Action(msg) => s.status = msg,
                                    RunnerEvent::Cost {
                                        usd, latency_ms, ..
                                    } => {
                                        s.total_usd += usd;
                                        s.last_latency_ms = latency_ms;
                                    }
                                    RunnerEvent::EpisodeSaved(ep_id) => {
                                        s.last_episode_id = Some(ep_id);
                                        s.last_feedback = None;
                                    }
                                    RunnerEvent::Finished(msg) => s.status = msg,
                                }
                            }
                            ctx_ev.request_repaint();
                        };

                        let result = run_goal_with_events(
                            &goal_text,
                            opts,
                            &cfg_exec,
                            client,
                            think_opt.as_ref(),
                            &safety_exec,
                            &overlay_exec,
                            true,
                            &mut on_event,
                        );

                        if let Ok(mut s) = st.lock() {
                            match result {
                                Ok(true) => {
                                    if idx < s.steps.len() {
                                        s.steps[idx].state = StepState::Done;
                                    }
                                }
                                Ok(false) => {
                                    if idx < s.steps.len() {
                                        s.steps[idx].state = StepState::Failed;
                                    }
                                }
                                Err(e) => {
                                    if idx < s.steps.len() {
                                        s.steps[idx].state = StepState::Failed;
                                    }
                                    s.error = Some(format!("{e}"));
                                }
                            }
                            s.acting = false;
                        }
                        ctx.request_repaint();
                    }
                }
            });
        }

        Self {
            input_text: String::new(),
            listening: false,
            drawer_open: false,
            current_h: BAR_H_COMPACT,
            allow_capture,
            listener: None,
            chunk_tx,
            step_queue,
            step_wake_tx,
            state,
            live_level_bits,
            abort_flag,
            hotkey_toggle,
            capture_excluded: false,
            cfg,
            safety,
            qwen_child,
            whisper_child,
        }
    }

    fn toggle_mic(&mut self) {
        if self.listening {
            if let Some(l) = self.listener.take() {
                l.stop();
            }
            self.listening = false;
            if let Ok(mut s) = self.state.lock() {
                if !s.acting {
                    s.status = "Pronto".to_string();
                }
            }
        } else {
            match ContinuousListener::start(self.chunk_tx.clone(), Arc::clone(&self.live_level_bits))
            {
                Ok(l) => {
                    self.listener = Some(l);
                    self.listening = true;
                    if let Ok(mut s) = self.state.lock() {
                        s.error = None;
                        s.status = "Ouvindo...".to_string();
                    }
                }
                Err(e) => {
                    if let Ok(mut s) = self.state.lock() {
                        s.error = Some(format!("Mic: {e}"));
                    }
                }
            }
        }
    }

    fn submit_text(&mut self) {
        let raw = self.input_text.trim().to_string();
        if raw.is_empty() {
            return;
        }
        self.input_text.clear();
        if is_abort_command(&raw) {
            self.stop_all();
            return;
        }
        let steps = split_into_steps(&raw);
        if !steps.is_empty() {
            enqueue_steps(&self.state, &self.step_queue, &self.step_wake_tx, &raw, steps);
        }
    }

    fn vote_feedback(&self, score: i8) {
        let ep_opt = self.state.lock().ok().and_then(|mut s| {
            let id = s.last_episode_id.clone()?;
            s.last_feedback = Some(score);
            Some(id)
        });
        if let Some(id) = ep_opt {
            let _ = episodes::append_feedback(&self.cfg.log_dir, &id, score);
        }
    }

    fn stop_all(&mut self) {
        self.abort_flag.store(true, Ordering::SeqCst);
        self.safety.set_active(false);
        if let Ok(mut q) = self.step_queue.lock() {
            q.clear();
        }
        if let Ok(mut s) = self.state.lock() {
            s.acting = false;
            s.status = "Parado".to_string();
        }
    }

    fn apply_capture_exclusion(&mut self) {
        if self.allow_capture || self.capture_excluded {
            return;
        }
        unsafe {
            if let Ok(hwnd) = FindWindowW(None, w!("DriveClick")) {
                if !hwnd.0.is_null() {
                    let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
                    self.capture_excluded = true;
                }
            }
        }
    }
}

fn find_local_hybrid_runtime() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = find_project_root(&exe) {
            roots.push(root);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    for root in roots {
        if let Some((model_dir, _label)) = driveclick::config::detect_local_hybrid_model(&root) {
            let py = root.join(".venv-server").join("Scripts").join("python.exe");
            let script = root.join("server").join("serve_hybrid.py");
            return Some((py, script, model_dir));
        }
    }
    None
}

fn find_local_qwen_runtime() -> Option<(PathBuf, PathBuf)> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = find_project_root(&exe) {
            roots.push(root);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    for root in roots {
        let exe = root.join("runtime").join("llama").join("llama-server.exe");
        let model = root
            .join("runtime")
            .join("models")
            .join("qwen2.5-3b-instruct-q4_k_m.gguf");
        if exe.exists() && model.exists() {
            return Some((exe, model));
        }
    }
    None
}

fn enqueue_steps(
    state: &Arc<Mutex<SharedState>>,
    queue: &Arc<Mutex<VecDeque<usize>>>,
    wake: &mpsc::Sender<()>,
    transcript: &str,
    new_steps: Vec<String>,
) {
    let Ok(mut s) = state.lock() else {
        return;
    };
    s.transcript = transcript.to_string();
    if !s.acting && s.steps.iter().all(|it| it.state != StepState::Queued) {
        s.steps.clear();
    }
    let start_idx = s.steps.len();
    for text in new_steps {
        s.steps.push(StepItem {
            text,
            state: StepState::Queued,
        });
    }
    let end_idx = s.steps.len();
    s.status = format!("{} etapa(s) na fila", end_idx - start_idx);
    drop(s);

    if let Ok(mut q) = queue.lock() {
        for i in start_idx..end_idx {
            q.push_back(i);
        }
    }
    let _ = wake.send(());
}

impl eframe::App for DriveClickApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.apply_capture_exclusion();

        if self.hotkey_toggle.swap(false, Ordering::SeqCst) {
            self.toggle_mic();
        }
        if self.listening {
            ctx.request_repaint_after(Duration::from_millis(50));
        }

        let snap = self.state.lock().map(|s| s.clone()).unwrap_or_default();
        let has_secondary = snap.error.is_some()
            || snap.acting
            || !snap.steps.is_empty()
            || (snap.last_episode_id.is_some() && snap.last_feedback.is_none())
            || self.drawer_open;

        let target_h = if has_secondary {
            BAR_H_EXPANDED
        } else {
            BAR_H_COMPACT
        };
        if (target_h - self.current_h).abs() > 0.5 {
            self.current_h = target_h;
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(Vec2::new(BAR_W, target_h)));
        }

        let border_color = if snap.error.is_some() {
            RED
        } else if snap.acting {
            AMBER
        } else if self.listening {
            CYAN
        } else {
            BORDER_IDLE
        };

        let led_color = if snap.error.is_some() {
            RED
        } else if snap.acting {
            AMBER
        } else if self.listening {
            CYAN
        } else if snap.qwen_online && snap.whisper_device != "..." {
            GREEN
        } else {
            TEXT_MUTED
        };

        let live_level = f32::from_bits(self.live_level_bits.load(Ordering::Relaxed));
        let backend_label = if self.cfg.is_remote_backend() {
            "API"
        } else {
            "Local"
        };

        let outer_radius = if has_secondary { 20 } else { 24 };

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::TRANSPARENT).inner_margin(2))
            .show(ctx, |ui| {
                let outer = egui::Frame::NONE
                    .fill(BG_CAPSULE)
                    .corner_radius(CornerRadius::same(outer_radius))
                    .stroke(Stroke::new(1.0_f32, border_color))
                    .inner_margin(egui::Margin::symmetric(10, 7));

                outer.show(ui, |ui| {
                    // Row 1: compact single-line capsule (50 px total height).
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        let row_h = 32.0;

                        // Draggable brand mark + live status LED.
                        let (logo_rect, logo_resp) =
                            ui.allocate_exact_size(Vec2::new(26.0, row_h), Sense::drag());
                        let mark_rect = Rect::from_center_size(logo_rect.center(), Vec2::new(24.0, 24.0));
                        paint_logo(ui.painter(), mark_rect, led_color);
                        if logo_resp.drag_started() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                        }
                        logo_resp.on_hover_text("Arraste para mover a cápsula DriveClick");

                        // Vector mic button (expands gently into pill with live bars when listening).
                        let mic_w = if self.listening { 56.0 } else { 30.0 };
                        let (mic_rect, mic_resp) =
                            ui.allocate_exact_size(Vec2::new(mic_w, 30.0), Sense::click());
                        let mic_fill = if self.listening {
                            Color32::from_rgb(17, 45, 56)
                        } else if mic_resp.hovered() {
                            BG_HOVER
                        } else {
                            BG_SURFACE
                        };
                        let mic_stroke = if self.listening {
                            Stroke::new(1.0_f32, CYAN)
                        } else {
                            Stroke::new(0.8_f32, Color32::from_rgb(56, 64, 82))
                        };
                        ui.painter().rect_filled(mic_rect, CornerRadius::same(15), mic_fill);
                        ui.painter().rect_stroke(
                            mic_rect,
                            CornerRadius::same(15),
                            mic_stroke,
                            StrokeKind::Inside,
                        );
                        if self.listening {
                            let icon_c = Pos2::new(mic_rect.left() + 14.0, mic_rect.center().y);
                            paint_mic_icon(ui.painter(), icon_c, CYAN);
                            let bars_rect = Rect::from_min_max(
                                Pos2::new(mic_rect.left() + 26.0, mic_rect.top() + 7.0),
                                Pos2::new(mic_rect.right() - 7.0, mic_rect.bottom() - 7.0),
                            );
                            paint_level_bars(ui.painter(), bars_rect, live_level);
                        } else {
                            let col = if mic_resp.hovered() { TEXT_PRIMARY } else { TEXT_MUTED };
                            paint_mic_icon(ui.painter(), mic_rect.center(), col);
                        }
                        if mic_resp
                            .on_hover_text("Voz contínua (Ctrl+Shift+Space)")
                            .clicked()
                        {
                            self.toggle_mic();
                        }

                        // Frameless center command input.
                        let right_reserve = 86.0 + 7.0 + 28.0 + 8.0;
                        let input_w = (ui.available_width() - right_reserve).max(120.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(input_w, row_h),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                let te = egui::TextEdit::singleline(&mut self.input_text)
                                    .frame(false)
                                    .hint_text(
                                        RichText::new("Fale ou digite um comando...")
                                            .color(TEXT_MUTED)
                                            .size(13.0),
                                    )
                                    .text_color(TEXT_PRIMARY)
                                    .desired_width(input_w)
                                    .font(FontId::proportional(13.5));
                                let resp = ui.add(te);
                                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    self.submit_text();
                                    resp.request_focus();
                                }
                            },
                        );

                        // Right-aligned segmented control (Guia | Agir) + Stop / More (⋯).
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            // Stop button while acting, otherwise three-dots drawer toggle.
                            let (act_rect, act_resp) =
                                ui.allocate_exact_size(Vec2::new(28.0, 28.0), Sense::click());
                            if snap.acting {
                                let bg = if act_resp.hovered() {
                                    Color32::from_rgb(120, 32, 32)
                                } else {
                                    Color32::from_rgb(66, 24, 28)
                                };
                                ui.painter().circle_filled(act_rect.center(), 13.0, bg);
                                ui.painter().circle_stroke(
                                    act_rect.center(),
                                    13.0,
                                    Stroke::new(1.0_f32, RED),
                                );
                                let sq = Rect::from_center_size(act_rect.center(), Vec2::splat(8.0));
                                ui.painter().rect_filled(sq, CornerRadius::same(2), Color32::WHITE);
                                if act_resp.on_hover_text("Parar execução").clicked() {
                                    self.stop_all();
                                }
                            } else {
                                let bg = if self.drawer_open {
                                    BG_HOVER
                                } else if act_resp.hovered() {
                                    BG_SURFACE
                                } else {
                                    Color32::TRANSPARENT
                                };
                                ui.painter().circle_filled(act_rect.center(), 13.0, bg);
                                let dot_col = if self.drawer_open || act_resp.hovered() {
                                    TEXT_PRIMARY
                                } else {
                                    TEXT_MUTED
                                };
                                paint_dots_icon(ui.painter(), act_rect.center(), dot_col);
                                if act_resp
                                    .on_hover_text("Detalhes do sistema e fechar")
                                    .clicked()
                                {
                                    self.drawer_open = !self.drawer_open;
                                }
                            }

                            // Segmented toggle Guia | Agir.
                            let (seg_rect, seg_resp) =
                                ui.allocate_exact_size(Vec2::new(86.0, 28.0), Sense::click());
                            ui.painter().rect_filled(seg_rect, CornerRadius::same(14), BG_SURFACE);
                            ui.painter().rect_stroke(
                                seg_rect,
                                CornerRadius::same(14),
                                Stroke::new(0.8_f32, Color32::from_rgb(48, 55, 70)),
                                StrokeKind::Inside,
                            );
                            let half_w = seg_rect.width() / 2.0;
                            let left_r = Rect::from_min_size(
                                seg_rect.min + Vec2::new(2.0, 2.0),
                                Vec2::new(half_w - 2.0, seg_rect.height() - 4.0),
                            );
                            let right_r = Rect::from_min_size(
                                Pos2::new(seg_rect.min.x + half_w, seg_rect.min.y + 2.0),
                                Vec2::new(half_w - 2.0, seg_rect.height() - 4.0),
                            );
                            if snap.guide_mode {
                                ui.painter().rect_filled(left_r, CornerRadius::same(12), BG_ACTIVE_GUIDE);
                                ui.painter().rect_stroke(
                                    left_r,
                                    CornerRadius::same(12),
                                    Stroke::new(0.8_f32, Color32::from_rgb(34, 155, 178)),
                                    StrokeKind::Inside,
                                );
                            } else {
                                ui.painter().rect_filled(right_r, CornerRadius::same(12), BG_ACTIVE_ACT);
                                ui.painter().rect_stroke(
                                    right_r,
                                    CornerRadius::same(12),
                                    Stroke::new(0.8_f32, Color32::from_rgb(196, 126, 20)),
                                    StrokeKind::Inside,
                                );
                            }
                            ui.painter().text(
                                left_r.center(),
                                egui::Align2::CENTER_CENTER,
                                "Guia",
                                FontId::proportional(11.5),
                                if snap.guide_mode { CYAN } else { TEXT_MUTED },
                            );
                            ui.painter().text(
                                right_r.center(),
                                egui::Align2::CENTER_CENTER,
                                "Agir",
                                FontId::proportional(11.5),
                                if !snap.guide_mode { AMBER } else { TEXT_MUTED },
                            );
                            let click_x = seg_resp.interact_pointer_pos().map(|p| p.x);
                            if seg_resp
                                .on_hover_text("Guia: só destaca | Agir: clica e digita")
                                .clicked()
                            {
                                if let Ok(mut s) = self.state.lock() {
                                    if let Some(x) = click_x {
                                        s.guide_mode = x < seg_rect.center().x;
                                    } else {
                                        s.guide_mode = !s.guide_mode;
                                    }
                                }
                            }
                        });
                    });

                    // Row 2: conditional hairline-separated drawer / error / steps strip.
                    if has_secondary {
                        ui.add_space(4.0);
                        let (div_rect, _) =
                            ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
                        ui.painter().rect_filled(div_rect, CornerRadius::ZERO, DIVIDER);
                        ui.add_space(4.0);

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            if let Some(err) = &snap.error {
                                ui.label(
                                    RichText::new(shorten(err, 56)).color(RED).size(11.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if tiny_icon_btn(ui, "Fechar erro", TEXT_MUTED, paint_close_icon)
                                        .clicked()
                                    {
                                        if let Ok(mut s) = self.state.lock() {
                                            s.error = None;
                                        }
                                    }
                                });
                            } else if snap.acting || (!snap.steps.is_empty() && !self.drawer_open) {
                                for item in snap.steps.iter().rev().take(3).rev() {
                                    let col = match item.state {
                                        StepState::Done => GREEN,
                                        StepState::Running => AMBER,
                                        StepState::Queued => TEXT_MUTED,
                                        StepState::Failed => RED,
                                    };
                                    let txt = shorten(&item.text, 20);
                                    egui::Frame::NONE
                                        .fill(BG_SURFACE)
                                        .corner_radius(CornerRadius::same(9))
                                        .inner_margin(egui::Margin::symmetric(7, 2))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 5.0;
                                                let (dr, _) = ui.allocate_exact_size(
                                                    Vec2::splat(6.0),
                                                    Sense::hover(),
                                                );
                                                ui.painter().circle_filled(dr.center(), 2.6, col);
                                                ui.label(
                                                    RichText::new(txt).color(TEXT_PRIMARY).size(10.8),
                                                );
                                            });
                                        });
                                }

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if !snap.acting
                                        && tiny_icon_btn(ui, "Limpar etapas", TEXT_MUTED, paint_close_icon)
                                            .clicked()
                                    {
                                        if let Ok(mut s) = self.state.lock() {
                                            s.steps.clear();
                                            s.last_episode_id = None;
                                            s.last_feedback = None;
                                        }
                                    }
                                    if snap.last_episode_id.is_some() {
                                        let down_sel = snap.last_feedback == Some(-1);
                                        if ui
                                            .add_sized(
                                                [24.0, 18.0],
                                                egui::Button::new(
                                                    RichText::new("-1")
                                                        .color(if down_sel { Color32::WHITE } else { RED })
                                                        .size(10.0),
                                                )
                                                .fill(if down_sel { RED } else { BG_SURFACE })
                                                .corner_radius(CornerRadius::same(6)),
                                            )
                                            .on_hover_text("Marcar episódio como ruim")
                                            .clicked()
                                        {
                                            self.vote_feedback(-1);
                                        }
                                        let up_sel = snap.last_feedback == Some(1);
                                        if ui
                                            .add_sized(
                                                [24.0, 18.0],
                                                egui::Button::new(
                                                    RichText::new("+1")
                                                        .color(if up_sel { Color32::WHITE } else { GREEN })
                                                        .size(10.0),
                                                )
                                                .fill(if up_sel { GREEN } else { BG_SURFACE })
                                                .corner_radius(CornerRadius::same(6)),
                                            )
                                            .on_hover_text("Marcar episódio como bom")
                                            .clicked()
                                        {
                                            self.vote_feedback(1);
                                        }
                                    }
                                });
                            } else {
                                // Details drawer (mode Local/API, Qwen, Whisper, latency, cost, close).
                                status_pill(
                                    ui,
                                    backend_label,
                                    if self.cfg.is_remote_backend() { CYAN } else { GREEN },
                                );
                                status_pill(
                                    ui,
                                    "Qwen",
                                    if snap.qwen_online { GREEN } else { TEXT_MUTED },
                                )
                                .on_hover_text(format!("Sistema 2: {}", snap.qwen_model));
                                status_pill(
                                    ui,
                                    &snap.whisper_device,
                                    if snap.whisper_device == "ERR" {
                                        RED
                                    } else if snap.whisper_device == "..." {
                                        TEXT_MUTED
                                    } else {
                                        GREEN
                                    },
                                )
                                .on_hover_text(format!("Whisper: {}", snap.whisper_model));

                                if snap.last_latency_ms > 0 {
                                    ui.label(
                                        RichText::new(format!("{}ms", snap.last_latency_ms))
                                            .color(TEXT_MUTED)
                                            .size(10.5),
                                    );
                                }
                                ui.label(
                                    RichText::new(format!("${:.4}", snap.total_usd))
                                        .color(TEXT_MUTED)
                                        .size(10.5),
                                );

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if tiny_icon_btn(ui, "Encerrar DriveClick", RED, paint_close_icon)
                                        .clicked()
                                    {
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }
                                });
                            }
                        });
                    }
                });
            });
    }
}

fn status_pill(ui: &mut egui::Ui, label: &str, dot_color: Color32) -> egui::Response {
    egui::Frame::NONE
        .fill(BG_SURFACE)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let (dr, _) = ui.allocate_exact_size(Vec2::splat(6.0), Sense::hover());
                ui.painter().circle_filled(dr.center(), 2.5, dot_color);
                ui.label(RichText::new(label).color(TEXT_PRIMARY).size(10.2));
            })
        })
        .response
}

fn tiny_icon_btn(
    ui: &mut egui::Ui,
    tooltip: &str,
    color: Color32,
    draw_fn: fn(&egui::Painter, Pos2, Color32),
) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
    if resp.hovered() {
        ui.painter().circle_filled(r.center(), 9.0, BG_HOVER);
    }
    let c = if resp.hovered() { TEXT_PRIMARY } else { color };
    draw_fn(ui.painter(), r.center(), c);
    resp.on_hover_text(tooltip)
}

fn paint_logo(painter: &egui::Painter, rect: Rect, led_color: Color32) {
    painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgb(20, 25, 36));
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0_f32, Color32::from_rgb(52, 64, 84)),
        StrokeKind::Inside,
    );
    let c = rect.center();
    let pts = vec![
        Pos2::new(c.x - 4.5, c.y - 5.5),
        Pos2::new(c.x - 4.5, c.y + 5.5),
        Pos2::new(c.x - 0.8, c.y + 2.2),
        Pos2::new(c.x + 5.0, c.y + 2.2),
        Pos2::new(c.x - 4.5, c.y - 5.5),
    ];
    painter.add(egui::Shape::line(pts, Stroke::new(1.8_f32, CYAN)));
    painter.circle_filled(Pos2::new(rect.right() - 4.5, rect.top() + 4.5), 2.5, led_color);
}

fn paint_mic_icon(painter: &egui::Painter, c: Pos2, color: Color32) {
    // Minimal capsule + cradle arc + stem + base.
    let cap = Rect::from_center_size(Pos2::new(c.x, c.y - 2.2), Vec2::new(5.6, 8.6));
    painter.rect_stroke(cap, CornerRadius::same(3), Stroke::new(1.4_f32, color), StrokeKind::Inside);
    let cradle = vec![
        Pos2::new(c.x - 4.8, c.y - 0.5),
        Pos2::new(c.x - 4.4, c.y + 2.2),
        Pos2::new(c.x, c.y + 3.8),
        Pos2::new(c.x + 4.4, c.y + 2.2),
        Pos2::new(c.x + 4.8, c.y - 0.5),
    ];
    painter.add(egui::Shape::line(cradle, Stroke::new(1.3_f32, color)));
    painter.line_segment([Pos2::new(c.x, c.y + 3.8), Pos2::new(c.x, c.y + 6.4)], Stroke::new(1.3_f32, color));
    painter.line_segment([Pos2::new(c.x - 2.6, c.y + 6.4), Pos2::new(c.x + 2.6, c.y + 6.4)], Stroke::new(1.3_f32, color));
}

fn paint_dots_icon(painter: &egui::Painter, c: Pos2, color: Color32) {
    for dx in [-4.5, 0.0, 4.5] {
        painter.circle_filled(Pos2::new(c.x + dx, c.y), 1.4, color);
    }
}

fn paint_close_icon(painter: &egui::Painter, c: Pos2, color: Color32) {
    let d = 3.2;
    painter.line_segment([Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d)], Stroke::new(1.4_f32, color));
    painter.line_segment([Pos2::new(c.x - d, c.y + d), Pos2::new(c.x + d, c.y - d)], Stroke::new(1.4_f32, color));
}

fn paint_level_bars(painter: &egui::Painter, rect: Rect, level: f32) {
    let weights = [0.45, 0.80, 1.0, 0.72, 0.42];
    let bar_w = 2.6;
    let gap = 2.0;
    let total_w = weights.len() as f32 * bar_w + (weights.len() - 1) as f32 * gap;
    let start_x = rect.center().x - total_w / 2.0;

    for (i, w) in weights.iter().enumerate() {
        let h = (3.0 + level * w * (rect.height() - 3.0)).clamp(3.0, rect.height());
        let x = start_x + i as f32 * (bar_w + gap);
        let y = rect.center().y - h / 2.0;
        let r = Rect::from_min_size(Pos2::new(x, y), Vec2::new(bar_w, h));
        painter.rect_filled(r, CornerRadius::same(2), CYAN);
    }
}

fn build_app_icon() -> egui::IconData {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let idx = (y * size + x) * 4;
            let fx = x as f32;
            let fy = y as f32;
            let dx = (fx - 15.5).abs();
            let dy = (fy - 15.5).abs();
            let inside = dx <= 14.0 && dy <= 14.0 && (dx + dy <= 24.5);
            if !inside {
                continue;
            }
            let mut col = [17u8, 20u8, 27u8, 255u8];
            if dx > 12.6 || dy > 12.6 || (dx + dy > 22.8) {
                col = [34, 211, 238, 255];
            }
            let on_shaft = fx >= 10.0 && fx <= 13.0 && fy >= 8.0 && fy <= 23.0;
            let on_diag = fx >= 10.0 && fx <= 22.0 && (fy - (8.0 + (fx - 10.0) * 0.85)).abs() < 1.9;
            if on_shaft || on_diag {
                col = [34, 211, 238, 255];
            }
            let dist_dot = ((fx - 21.5).powi(2) + (fy - 10.5).powi(2)).sqrt();
            if dist_dot < 2.6 {
                col = [52, 211, 153, 255];
            }
            rgba[idx..idx + 4].copy_from_slice(&col);
        }
    }
    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn hotkey_down() -> bool {
    unsafe {
        (GetAsyncKeyState(VK_CONTROL.0 as i32) as u16 & 0x8000) != 0
            && (GetAsyncKeyState(VK_SHIFT.0 as i32) as u16 & 0x8000) != 0
            && (GetAsyncKeyState(VK_SPACE.0 as i32) as u16 & 0x8000) != 0
    }
}

fn shorten(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn main() -> eframe::Result<()> {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let allow_capture = std::env::args().any(|a| a == "--allow-capture");
    let (sw, _sh) = uia::screen_dimensions();
    let x = ((sw as f32 - BAR_W) / 2.0).max(8.0);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(WINDOW_TITLE)
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top()
            .with_resizable(false)
            .with_inner_size([BAR_W, BAR_H_COMPACT])
            .with_position([x, 10.0])
            .with_icon(build_app_icon())
            .with_taskbar(true),
        ..Default::default()
    };

    eframe::run_native(
        WINDOW_TITLE,
        options,
        Box::new(move |cc| Ok(Box::new(DriveClickApp::new(cc, allow_capture)))),
    )
}
