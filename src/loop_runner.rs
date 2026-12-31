use std::thread;
use std::time::Duration;

use anyhow::Result;

use crate::act;
use crate::config::Config;
use crate::episodes::{self, CompactElement, EpisodeRecord, EpisodeStep};
use crate::jev::questions::{
    build_request, decide_action, goal_done_score, is_risky_score, needs_thinking_score,
    PlannedAction,
};
use crate::jev::JevClient;
use crate::memory::{self, ProceduralSkill, RecordedStep};
use crate::observe::skeleton::SkeletonTracker;
use crate::observe::{capture, uia, PixelRect, WindowSnapshot};
use crate::overlay::OverlayHandle;
use crate::planner::normalize_goal_with_apps;
use crate::safety::SafetyGuard;
use crate::think::ThinkClient;

#[derive(Debug, Clone, Copy)]
pub struct RunOptions {
    pub dry_run: bool,
    pub guide_only: bool,
    pub force_visual: bool,
    pub max_steps: usize,
}

#[derive(Debug, Clone)]
pub enum RunnerEvent {
    StepStatus(String),
    Action(String),
    Cost {
        tokens: u64,
        usd: f64,
        latency_ms: u128,
    },
    EpisodeSaved(String),
    Finished(String),
}

pub fn run_goal(
    goal: &str,
    opts: RunOptions,
    cfg: &Config,
    client: &mut JevClient,
    think: Option<&ThinkClient>,
    safety: &SafetyGuard,
    overlay: &OverlayHandle,
) -> Result<()> {
    let mut noop = |_ev: RunnerEvent| {};
    let _ = run_goal_with_events(
        goal,
        opts,
        cfg,
        client,
        think,
        safety,
        overlay,
        false,
        &mut noop,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_goal_with_events(
    goal: &str,
    opts: RunOptions,
    cfg: &Config,
    client: &mut JevClient,
    think: Option<&ThinkClient>,
    safety: &SafetyGuard,
    overlay: &OverlayHandle,
    use_gui_bar: bool,
    on_event: &mut dyn FnMut(RunnerEvent),
) -> Result<bool> {
    safety.clear_pause();
    safety.set_active(!opts.dry_run && !opts.guide_only);
    if !use_gui_bar {
        overlay.status(&format!("Meta: {}", shorten(goal, 48)));
    }
    on_event(RunnerEvent::StepStatus(format!(
        "Analisando: {}",
        shorten(goal, 42)
    )));

    let episode_id = episodes::new_episode_id();
    let mut recorded_steps: Vec<EpisodeStep> = Vec::new();
    let mut outcome = "max_steps".to_string();
    let mut prev_state_sig: Option<(String, String, usize)> = None;

    let mut effective_goal = goal.to_string();
    let mut normalized_once = false;
    let mut tried_recovery = false;
    let mut generated_free_text = false;
    let mut last_click_rect: Option<(crate::observe::PixelRect, String)> = None;
    let mut last_taskbar_key: Option<String> = None;
    let mut history: Vec<String> = Vec::new();
    let mut last_hash: Option<u64> = None;
    let mut visual_next = opts.force_visual;
    let mut completed = false;
    let mut skel_tracker = SkeletonTracker::new();
    let mut tried_memory = false;
    let mut replayable_steps: Vec<RecordedStep> = Vec::new();
    let mut used_any_system2 = false;
    let mut saw_risky = false;
    let mut initial_process = String::new();
    let mut closed_process: Option<String> = None;

    for step in 1..=opts.max_steps {
        if safety.is_killed() {
            println!("[PARADO] Duplo Esc detectado.");
            on_event(RunnerEvent::Finished("Parado (Esc x2)".to_string()));
            outcome = "killed".to_string();
            break;
        }
        if safety.is_paused() {
            println!("[PAUSADO] Intervenção física detectada (mouse/teclado).");
            on_event(RunnerEvent::Finished("Pausado".to_string()));
            outcome = "paused".to_string();
            break;
        }

        let snapshot = uia::snapshot_foreground()?;
        if initial_process.is_empty() {
            initial_process = snapshot.process_name.clone();
        }
        if let Some(ref cp) = closed_process {
            if !snapshot.process_name.eq_ignore_ascii_case(cp)
                && !is_process_active_on_taskbar(&snapshot, cp)
            {
                println!("[OK] Processo {cp} encerrado.");
                on_event(RunnerEvent::Finished("Concluído".to_string()));
                outcome = "done".to_string();
                completed = true;
                break;
            }
        }
        let skel_delta = skel_tracker.diff_and_update(&snapshot);
        if step > 1 {
            println!("  [SKELETON] {}", skel_delta.summary_line());
        }
        let cur_sig = (
            snapshot.title.clone(),
            snapshot.process_name.clone(),
            snapshot.elements.len(),
        );
        let screen_changed = prev_state_sig
            .as_ref()
            .map(|p| p != &cur_sig)
            .unwrap_or(false);
        prev_state_sig = Some(cur_sig);

        if !normalized_once {
            let taskbar_names: Vec<String> = snapshot
                .elements
                .iter()
                .filter(|e| e.role == "taskbar_button")
                .map(|e| e.name.clone())
                .collect();
            let norm = normalize_goal_with_apps(&effective_goal, &taskbar_names);
            if norm != effective_goal {
                println!("[CORRIGIDO] {:?} -> {:?}", effective_goal, norm);
                effective_goal = norm;
                on_event(RunnerEvent::StepStatus(format!(
                    "Entendi: {}",
                    shorten(&effective_goal, 42)
                )));
            }
            normalized_once = true;
        }

        // Procedural memory fast-path: replay proven deterministic skills at $0 cost before calling System 1.
        if !tried_memory {
            tried_memory = true;
            if let Some(skill) =
                memory::find_matching_skill(&cfg.log_dir, &effective_goal, &snapshot.process_name)
            {
                if can_resolve_skill(&skill, &snapshot) {
                    if opts.dry_run || opts.guide_only {
                        if let Some(rect) = memory::skill_first_rect(&snapshot, &skill) {
                            if use_gui_bar {
                                overlay.highlight_only(rect);
                            } else {
                                overlay.highlight(rect, "MEMÓRIA (0 tokens)");
                            }
                        }
                        println!(
                            "[MEMÓRIA] Reexecutaria skill {} ({} passo(s), hits={}, 0 tokens)",
                            skill.id,
                            skill.steps.len(),
                            skill.hits
                        );
                        on_event(RunnerEvent::Finished("Memória (0 tokens)".to_string()));
                        safety.set_active(false);
                        let rec = EpisodeRecord {
                            episode_id: episode_id.clone(),
                            ts: episodes::now_unix_secs(),
                            goal: goal.to_string(),
                            effective_goal,
                            outcome: "memory_dry".to_string(),
                            steps: recorded_steps,
                        };
                        let _ = episodes::append_episode(&cfg.log_dir, &rec);
                        on_event(RunnerEvent::EpisodeSaved(episode_id));
                        return Ok(true);
                    }

                    println!(
                        "[MEMÓRIA] Executando skill {} ({} passo(s), hits={}, 0 tokens)",
                        skill.id,
                        skill.steps.len(),
                        skill.hits
                    );
                    if execute_skill(&skill, &snapshot, safety, overlay, use_gui_bar, on_event)? {
                        let _ = memory::record_hit(&cfg.log_dir, &skill);
                        on_event(RunnerEvent::Finished("Memória OK".to_string()));
                        safety.set_active(false);
                        let rec = EpisodeRecord {
                            episode_id: episode_id.clone(),
                            ts: episodes::now_unix_secs(),
                            goal: goal.to_string(),
                            effective_goal,
                            outcome: "memory_hit".to_string(),
                            steps: recorded_steps,
                        };
                        let _ = episodes::append_episode(&cfg.log_dir, &rec);
                        on_event(RunnerEvent::EpisodeSaved(episode_id));
                        overlay.clear();
                        return Ok(true);
                    }
                    let _ = memory::record_failure(&cfg.log_dir, &effective_goal, &snapshot.process_name);
                    println!("[MEMÓRIA] Falha ao executar skill; caindo para Sistema 1.");
                } else {
                    let _ = memory::record_failure(&cfg.log_dir, &effective_goal, &snapshot.process_name);
                    println!("[MEMÓRIA] Tela divergiu; caindo para Sistema 1.");
                }
            }
        }

        let use_visual = visual_next || should_auto_visual(&effective_goal, &snapshot);
        let frame = if use_visual {
            Some(capture::capture_primary_screen()?)
        } else {
            None
        };

        if let Some(f) = &frame {
            if last_hash == Some(f.hash) && step > 1 && !visual_next {
                thread::sleep(Duration::from_millis(250));
            }
            last_hash = Some(f.hash);
        }

        let include_image = frame.is_some();
        let req = build_request(&client.model, &effective_goal, &snapshot, &history, include_image);
        let jpeg_ref = frame.as_ref().map(|f| f.jpeg_bytes.as_slice());

        let history_before_step: Vec<String> = history
            .iter()
            .rev()
            .take(6)
            .rev()
            .cloned()
            .collect();
        let result = client.call(&req, jpeg_ref, &effective_goal)?;
        let mut think_score = needs_thinking_score(&result.response);
        let mut risk_score = is_risky_score(&result.response);
        let mut done_score = goal_done_score(&result.response);
        let mut last_latency = result.latency_ms;
        on_event(RunnerEvent::Cost {
            tokens: result.response.usage.input_tokens,
            usd: result.est_usd,
            latency_ms: result.latency_ms,
        });
        let mut action =
            decide_action(&result.response, &effective_goal, &snapshot, include_image, cfg);

        println!(
            "[passo {step}/{}] {}ms | {} tok | ~${:.5} | visual={} | think={:.2} | ui={} | proc={} | {:?}",
            opts.max_steps,
            result.latency_ms,
            result.response.usage.input_tokens,
            result.est_usd,
            include_image,
            think_score,
            snapshot.elements.len(),
            snapshot.process_name,
            action
        );

        let mut used_system2 = false;
        let mut visual_used = include_image;

        // Retry once with screenshot + Box if UIA lacked the target or returned blocked.
        if matches!(action, PlannedAction::NeedVisualFallback) {
            if !include_image {
                let fb_frame = capture::capture_primary_screen()?;
                let fb_req = build_request(&client.model, &effective_goal, &snapshot, &history, true);
                let fb_res = client.call(&fb_req, Some(&fb_frame.jpeg_bytes), &effective_goal)?;
                last_latency = fb_res.latency_ms;
                think_score = think_score.max(needs_thinking_score(&fb_res.response));
                risk_score = is_risky_score(&fb_res.response);
                done_score = goal_done_score(&fb_res.response);
                visual_used = true;
                on_event(RunnerEvent::Cost {
                    tokens: fb_res.response.usage.input_tokens,
                    usd: fb_res.est_usd,
                    latency_ms: fb_res.latency_ms,
                });
                action = decide_action(&fb_res.response, &effective_goal, &snapshot, true, cfg);
                println!(
                    "  [fallback visual] {}ms | {} tok | ~${:.5} | {:?}",
                    fb_res.latency_ms,
                    fb_res.response.usage.input_tokens,
                    fb_res.est_usd,
                    action
                );
            } else {
                action = PlannedAction::Wait("alvo não encontrado".to_string());
            }
        }

        // System 2: generate free-form text when Jev wants to type without literal text in the command.
        action = resolve_free_text(
            action,
            &effective_goal,
            &snapshot.title,
            think,
            on_event,
            &mut used_system2,
        );

        // System 2: when Jev gets blocked with high needs_thinking (e.g. after focusing a chat box),
        // let Qwen generate the text and type/submit it directly into the focused field.
        if matches!(action, PlannedAction::Blocked(_))
            && think_score >= 0.70
            && !generated_free_text
        {
            if let Some(t) = think {
                generated_free_text = true;
                let field_label = last_click_rect
                    .as_ref()
                    .map(|(_, l)| l.as_str())
                    .unwrap_or("campo ativo");
                on_event(RunnerEvent::StepStatus("Qwen gerando texto...".to_string()));
                match t.generate_text_for_field(&effective_goal, &snapshot.title, field_label) {
                    Ok(text) => {
                        used_system2 = true;
                        let lower_goal = effective_goal.to_lowercase();
                        let submit = ["envi", "mande", "manda", "send", "submit", "pesquis", "busc"]
                            .iter()
                            .any(|kw| lower_goal.contains(kw));
                        let typed = PlannedAction::TypeFocused { text, submit };
                        action = if risk_score >= cfg.risk_threshold {
                            PlannedAction::NeedsConfirm {
                                inner: Box::new(typed),
                                reason: format!("risco={risk_score:.2}"),
                            }
                        } else {
                            typed
                        };
                        println!("  [Sistema 2 free-text] submit={submit} | {:?}", action);
                    }
                    Err(e) => {
                        println!("  [Sistema 2 free-text erro] {e}");
                    }
                }
            }
        }

        // System 2: attempt one recovery when System 1 returns Blocked.
        if let PlannedAction::Blocked(ref reason) = action {
            if !tried_recovery {
                if let Some(t) = think {
                    tried_recovery = true;
                    on_event(RunnerEvent::StepStatus("Qwen analisando bloqueio...".to_string()));
                    let preview: Vec<String> = snapshot
                        .elements
                        .iter()
                        .take(15)
                        .map(|e| format!("[{}] {}", e.role, e.name))
                        .collect();
                    match t.recover_from_block(
                        &effective_goal,
                        &snapshot.title,
                        &snapshot.process_name,
                        &preview,
                        &history,
                    ) {
                        Ok(advice) => {
                            used_system2 = true;
                            println!("  [Sistema 2 recovery] {:?}", advice);
                            if let Some(key) = advice.key {
                                if is_safe_recovery_key(&effective_goal, &key) {
                                    action = PlannedAction::PressKey { key };
                                } else {
                                    println!(
                                        "  [Sistema 2 recovery ignorado] atalho arriscado '{key}' para meta sem fechar aba/janela"
                                    );
                                }
                            } else if let Some(sub) = advice.next_subgoal {
                                effective_goal = sub;
                                history.push(format!("s2_replan({})", shorten(&effective_goal, 28)));
                                on_event(RunnerEvent::StepStatus(format!(
                                    "Replanejado: {}",
                                    shorten(&effective_goal, 34)
                                )));
                                continue;
                            } else {
                                let _ = reason;
                            }
                        }
                        Err(e) => {
                            println!("  [Sistema 2 indisponível] {e}");
                        }
                    }
                }
            }
        }

        // Prevent re-opening an app that is already closed when clicking a pinned-only taskbar button.
        if let PlannedAction::Click { ref label, .. } = action {
            if is_close_app_goal(&effective_goal) && is_pinned_only_taskbar_label(label) {
                println!("[OK] App já está fechado (ícone apenas fixado): {label}");
                on_event(RunnerEvent::Finished("App já fechado".to_string()));
                outcome = "done".to_string();
                completed = true;
                break;
            }
            if label.starts_with("[taskbar_button]") {
                if last_taskbar_key.as_deref() == Some(label.as_str()) {
                    println!("[OK] Evitando clique repetido na barra de tarefas: {label}");
                    on_event(RunnerEvent::Finished("Concluído".to_string()));
                    outcome = "done".to_string();
                    completed = true;
                    break;
                }
                last_taskbar_key = Some(label.clone());
            } else {
                last_taskbar_key = None;
            }
        }

        let sw = snapshot.screen_w.max(1) as f64;
        let sh = snapshot.screen_h.max(1) as f64;
        let compact_elements: Vec<CompactElement> = snapshot
            .elements
            .iter()
            .take(60)
            .map(|e| {
                let (cx, cy) = e.rect.center();
                CompactElement {
                    key: e.key.clone(),
                    role: e.role.clone(),
                    name: e.name.clone(),
                    pos: [
                        ((cx as f64 / sw) * 100.0).round() as i32,
                        ((cy as f64 / sh) * 100.0).round() as i32,
                    ],
                    focused: e.focused,
                }
            })
            .collect();

        recorded_steps.push(EpisodeStep {
            step,
            window_title: snapshot.title.clone(),
            process: snapshot.process_name.clone(),
            elements_count: snapshot.elements.len(),
            visual: visual_used,
            latency_ms: last_latency,
            action: action_label(&action),
            used_system2,
            screen_changed,
            elements: compact_elements,
            history: history_before_step,
            action_detail: Some(action_detail_full(&action)),
            risk_score: Some(risk_score),
            think_score: Some(think_score),
            goal_done_score: Some(done_score),
        });
        if used_system2 {
            used_any_system2 = true;
        }
        if risk_score >= cfg.risk_threshold || matches!(action, PlannedAction::NeedsConfirm { .. }) {
            saw_risky = true;
        }

        visual_next = opts.force_visual;

        match action {
            PlannedAction::Done => {
                if !use_gui_bar {
                    overlay.status("Concluído");
                }
                on_event(RunnerEvent::Finished("Concluído".to_string()));
                println!("[OK] Tarefa concluída.");
                outcome = "done".to_string();
                completed = true;
                break;
            }
            PlannedAction::Blocked(reason) => {
                if !use_gui_bar {
                    overlay.status(&format!("Bloqueado: {}", shorten(&reason, 36)));
                }
                on_event(RunnerEvent::Finished(format!(
                    "Bloqueado: {}",
                    shorten(&reason, 32)
                )));
                println!("[BLOQUEADO] {reason}");
                outcome = "blocked".to_string();
                break;
            }
            PlannedAction::NeedVisualFallback => {
                history.push("no_target".to_string());
                visual_next = true;
            }
            PlannedAction::Wait(reason) => {
                if !use_gui_bar {
                    overlay.status(&reason);
                }
                on_event(RunnerEvent::StepStatus(reason.clone()));
                history.push(format!("wait({reason})"));
                if !visual_used {
                    visual_next = true;
                }
                thread::sleep(Duration::from_millis(450));
            }
            PlannedAction::NeedsConfirm { inner, reason } => {
                let summary = format!("{inner:?} ({reason})");
                if let Some(rect) = action_rect(&inner) {
                    if use_gui_bar {
                        overlay.highlight_only(rect);
                    } else {
                        overlay.highlight(rect, &format!("CONFIRMAR: {reason}"));
                    }
                }
                if opts.dry_run || opts.guide_only {
                    println!("[DRY/GUIDE] Exigiria confirmação: {summary}");
                    on_event(RunnerEvent::Finished(format!("Confirmar: {reason}")));
                    outcome = "dry_confirm".to_string();
                    completed = true;
                    break;
                }
                if safety.confirm_risky(&summary) {
                    on_event(RunnerEvent::Action(action_label(&inner)));
                    execute_action(
                        &inner,
                        snapshot.hwnd,
                        safety,
                        overlay,
                        use_gui_bar,
                        &mut history,
                    )?;
                } else {
                    println!("[CANCELADO] Usuário negou ação arriscada.");
                    on_event(RunnerEvent::Finished("Cancelado".to_string()));
                    outcome = "denied".to_string();
                    break;
                }
            }
            other => {
                let lbl = action_label(&other);
                on_event(RunnerEvent::Action(lbl.clone()));
                if let Some(rect) = action_rect(&other) {
                    if use_gui_bar {
                        overlay.highlight_only(rect);
                    } else {
                        overlay.highlight(rect, &lbl);
                    }
                } else if !use_gui_bar {
                    overlay.status(&lbl);
                }

                if opts.dry_run || opts.guide_only {
                    println!("[DRY/GUIDE] Sem execução física.");
                    on_event(RunnerEvent::Finished(format!("Guia: {lbl}")));
                    if opts.guide_only {
                        thread::sleep(Duration::from_secs(2));
                    }
                    outcome = "guide".to_string();
                    completed = true;
                    break;
                }

                let is_circle = matches!(other, PlannedAction::CircleCursor { .. });
                let is_submit = matches!(
                    other,
                    PlannedAction::TypeAndEnter { .. }
                        | PlannedAction::TypeFocused { submit: true, .. }
                );
                let is_done_after = is_circle
                    || matches!(other, PlannedAction::TypeFocused { .. })
                    || (used_system2
                        && matches!(
                            other,
                            PlannedAction::TypeText { .. } | PlannedAction::TypeAndEnter { .. }
                        ));
                if let PlannedAction::Click { ref rect, ref label } = other {
                    last_click_rect = Some((*rect, label.clone()));
                    let lbl_low = label.to_lowercase();
                    if is_close_app_goal(&effective_goal)
                        && (lbl_low.contains("fechar") || lbl_low.contains("close"))
                        && !snapshot.process_name.is_empty()
                    {
                        closed_process = Some(snapshot.process_name.clone());
                    }
                }
                if let Some(rec_step) = to_recorded_step(&other, &snapshot) {
                    replayable_steps.push(rec_step);
                }
                execute_action(
                    &other,
                    snapshot.hwnd,
                    safety,
                    overlay,
                    use_gui_bar,
                    &mut history,
                )?;
                if is_done_after {
                    on_event(RunnerEvent::Finished("Concluído".to_string()));
                    outcome = "done".to_string();
                    completed = true;
                    break;
                }
                thread::sleep(Duration::from_millis(if is_submit { 600 } else { 320 }));
            }
        }
    }

    safety.set_active(false);
    if completed
        && !opts.dry_run
        && !opts.guide_only
        && !used_any_system2
        && !saw_risky
        && (1..=4).contains(&replayable_steps.len())
    {
        if memory::record_success(&cfg.log_dir, &effective_goal, &initial_process, replayable_steps.clone()).is_ok() {
            println!(
                "[MEMÓRIA] Skill salva ({} passo(s)) para {:?}.",
                replayable_steps.len(),
                effective_goal
            );
        }
    }
    let rec = EpisodeRecord {
        episode_id: episode_id.clone(),
        ts: episodes::now_unix_secs(),
        goal: goal.to_string(),
        effective_goal,
        outcome,
        steps: recorded_steps,
    };
    let _ = episodes::append_episode(&cfg.log_dir, &rec);
    on_event(RunnerEvent::EpisodeSaved(episode_id));

    println!(
        "[RESUMO] total_input_tokens={} | custo_estimado=~${:.5}",
        client.total_input_tokens, client.total_usd
    );
    thread::sleep(Duration::from_millis(300));
    overlay.clear();
    Ok(completed)
}

fn resolve_free_text(
    action: PlannedAction,
    goal: &str,
    window_title: &str,
    think: Option<&ThinkClient>,
    on_event: &mut dyn FnMut(RunnerEvent),
    used_system2: &mut bool,
) -> PlannedAction {
    match action {
        PlannedAction::NeedFreeText {
            rect,
            label,
            submit,
        } => {
            let Some(t) = think else {
                return PlannedAction::Blocked(
                    "Texto livre requer Sistema 2 (Qwen/Ollama) ou texto entre aspas.".to_string(),
                );
            };
            on_event(RunnerEvent::StepStatus("Qwen gerando texto...".to_string()));
            match t.generate_text_for_field(goal, window_title, &label) {
                Ok(text) => {
                    *used_system2 = true;
                    let resolved = if submit {
                        PlannedAction::TypeAndEnter { rect, text, label }
                    } else {
                        PlannedAction::TypeText { rect, text, label }
                    };
                    println!("  [Sistema 2 free-text] submit={submit} | {:?}", resolved);
                    resolved
                }
                Err(e) => PlannedAction::Blocked(format!("Sistema 2 falhou: {e}")),
            }
        }
        PlannedAction::NeedsConfirm { inner, reason } => {
            let resolved_inner =
                resolve_free_text(*inner, goal, window_title, think, on_event, used_system2);
            if matches!(resolved_inner, PlannedAction::Blocked(_)) {
                resolved_inner
            } else {
                PlannedAction::NeedsConfirm {
                    inner: Box::new(resolved_inner),
                    reason,
                }
            }
        }
        other => other,
    }
}

fn execute_action(
    action: &PlannedAction,
    target_hwnd: isize,
    safety: &SafetyGuard,
    overlay: &OverlayHandle,
    use_gui_bar: bool,
    history: &mut Vec<String>,
) -> Result<()> {
    if safety.is_killed() || safety.is_paused() {
        return Ok(());
    }
    match action {
        PlannedAction::Click { rect, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("click {label}"));
            }
            act::click(cx, cy)?;
            history.push(format!("click({label})"));
        }
        PlannedAction::DoubleClick { rect, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("dblclick {label}"));
            }
            act::double_click(cx, cy)?;
            history.push(format!("double_click({label})"));
        }
        PlannedAction::RightClick { rect, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("rclick {label}"));
            }
            act::right_click(cx, cy)?;
            history.push(format!("right_click({label})"));
        }
        PlannedAction::MoveCursor { rect, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("move {label}"));
            }
            act::move_mouse(cx, cy)?;
            history.push(format!("move_cursor({label})"));
        }
        PlannedAction::CircleCursor { screen_w, screen_h } => {
            if !use_gui_bar {
                overlay.status("rotacionando cursor");
            }
            act::circle_cursor(*screen_w, *screen_h, || {
                safety.is_killed() || safety.is_paused()
            })?;
            history.push("circle_cursor".to_string());
        }
        PlannedAction::TypeText { rect, text, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("type {}", shorten(text, 24)));
            }
            act::click(cx, cy)?;
            thread::sleep(Duration::from_millis(120));
            act::press_key("ctrl_a")?;
            act::press_key("backspace")?;
            thread::sleep(Duration::from_millis(40));
            act::type_unicode(text)?;
            history.push(format!("type({label}, {})", shorten(text, 24)));
        }
        PlannedAction::TypeAndEnter { rect, text, label } => {
            let (cx, cy) = rect.center();
            if use_gui_bar {
                overlay.highlight_only(*rect);
            } else {
                overlay.highlight(*rect, &format!("go {}", shorten(text, 24)));
            }
            act::click(cx, cy)?;
            thread::sleep(Duration::from_millis(120));
            act::press_key("ctrl_a")?;
            act::press_key("backspace")?;
            thread::sleep(Duration::from_millis(40));
            act::type_unicode(text)?;
            thread::sleep(Duration::from_millis(60));
            act::press_key("enter")?;
            history.push(format!("type_and_enter({label}, {})", shorten(text, 24)));
        }
        PlannedAction::TypeFocused { text, submit } => {
            if !use_gui_bar {
                overlay.status(&format!("type {}", shorten(text, 24)));
            }
            act::focus_window_if_bar_active(target_hwnd);
            act::type_unicode(text)?;
            if *submit {
                thread::sleep(Duration::from_millis(80));
                act::press_key("enter")?;
            }
            history.push(format!("type_focused({})", shorten(text, 24)));
        }
        PlannedAction::PressKey { key } => {
            if !use_gui_bar {
                overlay.status(&format!("key {key}"));
            }
            act::focus_window_if_bar_active(target_hwnd);
            act::press_key(key)?;
            history.push(format!("key({key})"));
        }
        PlannedAction::Scroll { delta } => {
            if !use_gui_bar {
                overlay.status(if *delta < 0 { "scroll down" } else { "scroll up" });
            }
            act::focus_window_if_bar_active(target_hwnd);
            act::scroll(*delta)?;
            history.push(if *delta < 0 {
                "scroll_down".to_string()
            } else {
                "scroll_up".to_string()
            });
        }
        _ => {}
    }
    Ok(())
}

fn action_rect(action: &PlannedAction) -> Option<crate::observe::PixelRect> {
    match action {
        PlannedAction::Click { rect, .. }
        | PlannedAction::DoubleClick { rect, .. }
        | PlannedAction::RightClick { rect, .. }
        | PlannedAction::MoveCursor { rect, .. }
        | PlannedAction::TypeText { rect, .. }
        | PlannedAction::TypeAndEnter { rect, .. } => Some(*rect),
        _ => None,
    }
}

fn action_label(action: &PlannedAction) -> String {
    match action {
        PlannedAction::Click { label, .. } => format!("click {label}"),
        PlannedAction::DoubleClick { label, .. } => format!("dblclick {label}"),
        PlannedAction::RightClick { label, .. } => format!("rclick {label}"),
        PlannedAction::MoveCursor { label, .. } => format!("move {label}"),
        PlannedAction::CircleCursor { .. } => "circle_cursor".to_string(),
        PlannedAction::TypeText { text, .. } => format!("type \"{}\"", shorten(text, 20)),
        PlannedAction::TypeAndEnter { text, .. } => format!("go \"{}\"", shorten(text, 20)),
        PlannedAction::TypeFocused { text, submit } => {
            if *submit {
                format!("s2_send \"{}\"", shorten(text, 20))
            } else {
                format!("s2_type \"{}\"", shorten(text, 20))
            }
        }
        PlannedAction::NeedFreeText { label, .. } => format!("s2_text({label})"),
        PlannedAction::PressKey { key } => format!("key {key}"),
        PlannedAction::Scroll { delta } => {
            if *delta < 0 {
                "scroll down".to_string()
            } else {
                "scroll up".to_string()
            }
        }
        _ => "ok".to_string(),
    }
}

fn find_el_by_rect<'a>(
    snapshot: &'a WindowSnapshot,
    rect: PixelRect,
) -> Option<&'a crate::observe::UiElement> {
    let (cx, cy) = rect.center();
    snapshot
        .elements
        .iter()
        .find(|e| e.rect == rect)
        .or_else(|| {
            snapshot.elements.iter().find(|e| {
                let (ex, ey) = e.rect.center();
                (ex - cx).abs() <= 4 && (ey - cy).abs() <= 4
            })
        })
}

fn to_recorded_step(action: &PlannedAction, snapshot: &WindowSnapshot) -> Option<RecordedStep> {
    match action {
        PlannedAction::Click { rect, .. } => {
            let el = find_el_by_rect(snapshot, *rect)?;
            if el.name.trim().is_empty() {
                return None;
            }
            Some(RecordedStep::ClickName {
                role: el.role.clone(),
                name: el.name.clone(),
            })
        }
        PlannedAction::DoubleClick { rect, .. } => {
            let el = find_el_by_rect(snapshot, *rect)?;
            if el.name.trim().is_empty() {
                return None;
            }
            Some(RecordedStep::DoubleClickName {
                role: el.role.clone(),
                name: el.name.clone(),
            })
        }
        PlannedAction::RightClick { rect, .. } => {
            let el = find_el_by_rect(snapshot, *rect)?;
            if el.name.trim().is_empty() {
                return None;
            }
            Some(RecordedStep::RightClickName {
                role: el.role.clone(),
                name: el.name.clone(),
            })
        }
        PlannedAction::PressKey { key } => Some(RecordedStep::PressKey { key: key.clone() }),
        PlannedAction::Scroll { delta } => Some(RecordedStep::Scroll { delta: *delta }),
        PlannedAction::CircleCursor { .. } => Some(RecordedStep::CircleCursor),
        PlannedAction::TypeText { rect, text, .. } => {
            let el = find_el_by_rect(snapshot, *rect)?;
            if el.name.trim().is_empty() {
                return None;
            }
            Some(RecordedStep::TypeLiteral {
                role: el.role.clone(),
                name: el.name.clone(),
                text: text.clone(),
                submit: false,
            })
        }
        PlannedAction::TypeAndEnter { rect, text, .. } => {
            let el = find_el_by_rect(snapshot, *rect)?;
            if el.name.trim().is_empty() {
                return None;
            }
            Some(RecordedStep::TypeLiteral {
                role: el.role.clone(),
                name: el.name.clone(),
                text: text.clone(),
                submit: true,
            })
        }
        _ => None,
    }
}

fn can_resolve_skill(skill: &ProceduralSkill, initial_snap: &WindowSnapshot) -> bool {
    if skill.steps.is_empty() {
        return false;
    }
    for st in &skill.steps {
        match st {
            RecordedStep::ClickName { role, name }
            | RecordedStep::DoubleClickName { role, name }
            | RecordedStep::RightClickName { role, name }
            | RecordedStep::TypeLiteral { role, name, .. } => {
                if memory::resolve_element(initial_snap, role, name).is_none() {
                    return false;
                }
            }
            RecordedStep::PressKey { .. }
            | RecordedStep::Scroll { .. }
            | RecordedStep::CircleCursor => {}
        }
    }
    true
}

fn execute_skill(
    skill: &ProceduralSkill,
    initial_snap: &WindowSnapshot,
    safety: &SafetyGuard,
    overlay: &OverlayHandle,
    use_gui_bar: bool,
    on_event: &mut dyn FnMut(RunnerEvent),
) -> Result<bool> {
    let mut history = Vec::new();
    for (idx, st) in skill.steps.iter().enumerate() {
        if safety.is_killed() || safety.is_paused() {
            return Ok(false);
        }
        let snap = if idx == 0 {
            initial_snap.clone()
        } else {
            uia::snapshot_foreground()?
        };
        let planned = match st {
            RecordedStep::ClickName { role, name } => {
                let Some(el) = memory::resolve_element(&snap, role, name) else {
                    return Ok(false);
                };
                PlannedAction::Click {
                    rect: el.rect,
                    label: format!("[{role}] {name}"),
                }
            }
            RecordedStep::DoubleClickName { role, name } => {
                let Some(el) = memory::resolve_element(&snap, role, name) else {
                    return Ok(false);
                };
                PlannedAction::DoubleClick {
                    rect: el.rect,
                    label: format!("[{role}] {name}"),
                }
            }
            RecordedStep::RightClickName { role, name } => {
                let Some(el) = memory::resolve_element(&snap, role, name) else {
                    return Ok(false);
                };
                PlannedAction::RightClick {
                    rect: el.rect,
                    label: format!("[{role}] {name}"),
                }
            }
            RecordedStep::PressKey { key } => PlannedAction::PressKey { key: key.clone() },
            RecordedStep::Scroll { delta } => PlannedAction::Scroll { delta: *delta },
            RecordedStep::CircleCursor => PlannedAction::CircleCursor {
                screen_w: snap.screen_w,
                screen_h: snap.screen_h,
            },
            RecordedStep::TypeLiteral {
                role,
                name,
                text,
                submit,
            } => {
                let Some(el) = memory::resolve_element(&snap, role, name) else {
                    return Ok(false);
                };
                if *submit {
                    PlannedAction::TypeAndEnter {
                        rect: el.rect,
                        text: text.clone(),
                        label: format!("[{role}] {name}"),
                    }
                } else {
                    PlannedAction::TypeText {
                        rect: el.rect,
                        text: text.clone(),
                        label: format!("[{role}] {name}"),
                    }
                }
            }
        };
        on_event(RunnerEvent::Action(format!("[MEM] {}", action_label(&planned))));
        execute_action(&planned, snap.hwnd, safety, overlay, use_gui_bar, &mut history)?;
        if idx + 1 < skill.steps.len() {
            thread::sleep(Duration::from_millis(320));
        }
    }
    Ok(true)
}

fn action_detail_full(action: &PlannedAction) -> String {
    match action {
        PlannedAction::Click { label, .. } => format!("click {label}"),
        PlannedAction::DoubleClick { label, .. } => format!("double_click {label}"),
        PlannedAction::RightClick { label, .. } => format!("right_click {label}"),
        PlannedAction::MoveCursor { label, .. } => format!("move_cursor {label}"),
        PlannedAction::CircleCursor { .. } => "circle_cursor".to_string(),
        PlannedAction::TypeText { label, text, .. } => format!("type_text {label}: {text}"),
        PlannedAction::TypeAndEnter { label, text, .. } => {
            format!("type_and_enter {label}: {text}")
        }
        PlannedAction::TypeFocused { text, submit } => {
            if *submit {
                format!("type_focused_submit: {text}")
            } else {
                format!("type_focused: {text}")
            }
        }
        PlannedAction::NeedFreeText { label, submit, .. } => {
            format!("need_free_text {label} (submit={submit})")
        }
        PlannedAction::PressKey { key } => format!("press_key {key}"),
        PlannedAction::Scroll { delta } => {
            if *delta < 0 {
                "scroll_down".to_string()
            } else {
                "scroll_up".to_string()
            }
        }
        PlannedAction::Wait(reason) => format!("wait: {reason}"),
        PlannedAction::Done => "done".to_string(),
        PlannedAction::Blocked(reason) => format!("blocked: {reason}"),
        PlannedAction::NeedVisualFallback => "need_visual_fallback".to_string(),
        PlannedAction::NeedsConfirm { inner, reason } => {
            format!("needs_confirm ({reason}): {}", action_detail_full(inner))
        }
    }
}

/// Blocks destructive tab/window closing recovery shortcuts when the user did not ask to close anything.
pub fn is_safe_recovery_key(goal: &str, key: &str) -> bool {
    if key.eq_ignore_ascii_case("ctrl_w") {
        let lower = goal.to_lowercase();
        return lower.contains("fech") || lower.contains("close");
    }
    true
}

/// True when the goal asks to close an application window (and not merely a single tab).
pub fn is_close_app_goal(goal: &str) -> bool {
    let lower = goal.to_lowercase();
    let asks_close = [
        "close", "fech", "encerr", "quit", "kill", "cerrar", "关闭",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    let mentions_tab = ["aba", "tab", "guia", "pestaña", "标签"]
        .iter()
        .any(|kw| lower.contains(kw));
    asks_close && !mentions_tab
}

/// True when a taskbar button represents a pinned (not running) application.
pub fn is_pinned_only_taskbar_label(label: &str) -> bool {
    let lower = label.to_lowercase();
    if !lower.starts_with("[taskbar_button]") {
        return false;
    }
    let running = lower.contains("em execução")
        || lower.contains("executando")
        || lower.contains("running");
    !running
}

fn is_process_active_on_taskbar(snapshot: &WindowSnapshot, process_name: &str) -> bool {
    let stem = process_name
        .to_lowercase()
        .trim_end_matches(".exe")
        .to_string();
    if stem.len() < 3 {
        return false;
    }
    snapshot.elements.iter().any(|e| {
        if e.role != "taskbar_button" {
            return false;
        }
        let name = e.name.to_lowercase();
        let running = name.contains("em execução")
            || name.contains("executando")
            || name.contains("running");
        running && name.contains(&stem)
    })
}

/// Automatically enables screenshot + Box on Electron/thin-UIA windows (<6 non-taskbar controls),
/// except when the user is just opening/switching to a known taskbar app (keeps those fast and text-only).
pub fn should_auto_visual(goal: &str, snapshot: &crate::observe::WindowSnapshot) -> bool {
    let window_ui_count = snapshot
        .elements
        .iter()
        .filter(|e| e.role != "taskbar_button")
        .count();
    if window_ui_count >= 6 {
        return false;
    }

    let lower = goal.to_lowercase();
    let is_switch_verb = [
        "abra", "abre", "abrir", "ir para", "mude para", "troque para", "foca", "foque",
    ]
    .iter()
    .any(|v| lower.contains(v));

    if is_switch_verb {
        for el in snapshot.elements.iter().filter(|e| e.role == "taskbar_button") {
            let head = el.name.split(" - ").next().unwrap_or(&el.name).trim();
            let clean = head
                .strip_suffix(" fixado")
                .or_else(|| head.strip_suffix(" fixada"))
                .unwrap_or(head)
                .trim()
                .to_lowercase();
            if clean.chars().count() >= 4 && lower.contains(&clean) {
                return false;
            }
        }
    }

    true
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

#[cfg(test)]
mod tests {
    use super::{
        is_close_app_goal, is_pinned_only_taskbar_label, is_safe_recovery_key, should_auto_visual,
    };
    use crate::observe::{PixelRect, UiElement, WindowSnapshot};

    #[test]
    fn test_close_app_goal_and_pinned_taskbar_guard() {
        assert!(is_close_app_goal("close brave"));
        assert!(is_close_app_goal("feche o Brave"));
        assert!(is_close_app_goal("encerrar bloco de notas"));
        assert!(is_close_app_goal("关闭浏览器"));
        assert!(!is_close_app_goal("feche a aba atual"));
        assert!(!is_close_app_goal("close this tab"));
        assert!(!is_close_app_goal("abra o Brave"));

        assert!(is_pinned_only_taskbar_label("[taskbar_button] Brave fixado"));
        assert!(!is_pinned_only_taskbar_label(
            "[taskbar_button] Brave - 1 janela em execução fixado"
        ));
        assert!(!is_pinned_only_taskbar_label(
            "[taskbar_button] Brave - 1 running window"
        ));
        assert!(!is_pinned_only_taskbar_label("[button] Fechar"));
    }

    #[test]
    fn test_is_safe_recovery_key_blocks_unrequested_ctrl_w() {
        assert!(!is_safe_recovery_key(
            "clique no botão inexistente ZYXW999",
            "ctrl_w"
        ));
        assert!(is_safe_recovery_key("feche a aba atual", "ctrl_w"));
        assert!(is_safe_recovery_key("close this tab", "ctrl_w"));
        assert!(is_safe_recovery_key(
            "clique no botão inexistente ZYXW999",
            "escape"
        ));
    }

    fn make_el(idx: usize, role: &str, name: &str) -> UiElement {
        UiElement {
            key: format!("el_{idx}"),
            index: idx,
            role: role.into(),
            name: name.into(),
            value: String::new(),
            focused: false,
            rect: PixelRect {
                left: 0,
                top: 0,
                right: 20,
                bottom: 20,
            },
        }
    }

    #[test]
    fn test_should_auto_visual_electron_vs_taskbar_and_rich_uia() {
        let mut electron_elements = (1..=5).map(|i| make_el(i, "button", "x")).collect::<Vec<_>>();
        electron_elements.push(make_el(6, "taskbar_button", "Brave - 1 janela em execução fixado"));
        electron_elements.push(make_el(7, "taskbar_button", "Claude - 1 janela em execução"));
        let electron = WindowSnapshot {
            hwnd: 1,
            process_name: "claude.exe".into(),
            title: "Claude".into(),
            screen_w: 1920,
            screen_h: 1080,
            elements: electron_elements,
            uia_ms: 10,
        };
        assert!(should_auto_visual("crie uma nova sessão", &electron));
        assert!(!should_auto_visual("abra o Brave", &electron));

        let rich_elements = (1..=6).map(|i| make_el(i, "button", "btn")).collect::<Vec<_>>();
        let rich = WindowSnapshot {
            elements: rich_elements,
            ..electron
        };
        assert!(!should_auto_visual("crie uma nova sessão", &rich));
    }
}
