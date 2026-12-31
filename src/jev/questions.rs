use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::config::Config;
use crate::jev::{Answer, AssetSpec, BoxCoords, SystemOneRequest, SystemOneResponse};
use crate::observe::{PixelRect, WindowSnapshot};

pub const SCREEN_ASSET_REF: &str = "screen-frame";
pub const SCREEN_PART_NAME: &str = "screen_img";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedAction {
    Done,
    Blocked(String),
    NeedVisualFallback,
    Wait(String),
    Click { rect: PixelRect, label: String },
    DoubleClick { rect: PixelRect, label: String },
    RightClick { rect: PixelRect, label: String },
    MoveCursor { rect: PixelRect, label: String },
    CircleCursor { screen_w: u32, screen_h: u32 },
    TypeText { rect: PixelRect, text: String, label: String },
    TypeAndEnter { rect: PixelRect, text: String, label: String },
    TypeFocused { text: String, submit: bool },
    NeedFreeText { rect: PixelRect, label: String, submit: bool },
    PressKey { key: String },
    Scroll { delta: i32 },
    NeedsConfirm { inner: Box<PlannedAction>, reason: String },
}

pub fn build_request(
    model: &str,
    goal: &str,
    snapshot: &WindowSnapshot,
    history: &[String],
    include_image: bool,
) -> SystemOneRequest {
    let mut elements_json = Vec::with_capacity(snapshot.elements.len());
    let sw = snapshot.screen_w.max(1) as f64;
    let sh = snapshot.screen_h.max(1) as f64;

    for el in &snapshot.elements {
        let (cx, cy) = el.rect.center();
        let cx_pct = ((cx as f64 / sw) * 100.0).round() as i32;
        let cy_pct = ((cy as f64 / sh) * 100.0).round() as i32;
        elements_json.push(json!({
            "key": el.key,
            "role": el.role,
            "name": el.name,
            "value": el.value,
            "focused": el.focused,
            "pos": [cx_pct, cy_pct],
        }));
    }

    let recent_history: Vec<&str> = history
        .iter()
        .rev()
        .take(6)
        .rev()
        .map(|s| s.as_str())
        .collect();

    let mut state = Map::new();
    state.insert("goal".into(), json!(goal));
    state.insert(
        "window".into(),
        json!({
            "title": snapshot.title,
            "process": snapshot.process_name,
            "screen_size": [snapshot.screen_w, snapshot.screen_h],
        }),
    );
    state.insert("history".into(), json!(recent_history));
    state.insert("elements".into(), Value::Array(elements_json));

    let assets = if include_image {
        state.insert("screen".into(), json!(SCREEN_ASSET_REF));
        let mut map = HashMap::new();
        map.insert(
            SCREEN_ASSET_REF.to_string(),
            AssetSpec {
                asset_type: "image".to_string(),
                part: SCREEN_PART_NAME.to_string(),
            },
        );
        Some(map)
    } else {
        None
    };

    let mut questions = HashMap::new();

    questions.insert(
        "goal_done".to_string(),
        json!({
            "type": "noul",
            "instructions": "Has the user's `goal` already been fully completed in the current `window` and `elements`?",
            "criteria": {
                "true": "The requested outcome is already achieved on screen.",
                "false": "Further steps are still needed to finish the goal."
            }
        }),
    );

    questions.insert(
        "operation".to_string(),
        json!({
            "type": "choice",
            "instructions": "Which single next operation advances the user's `goal` given `window`, `elements`, and `history`?",
            "criteria": {
                "click": "Single left-click a visible button, link, tab, menu item, checkbox, or field.",
                "double_click": "Double-click an icon, file, or item that requires double-click to open.",
                "right_click": "Open a context menu on a visible item.",
                "move_cursor": "Move or hover the mouse cursor over a visible element (or center of screen) without clicking.",
                "circle_cursor": "Move/rotate the mouse cursor in a circle around the screen.",
                "type_text": "Focus an input field and type literal text explicitly given in `goal` without pressing Enter.",
                "type_and_enter": "Focus a search box or browser address bar, replace its text with literal text/URL from `goal`, and press Enter immediately to submit or navigate.",
                "press_key": "Press a keyboard shortcut or special key (e.g. ctrl_t, ctrl_w, ctrl_l, enter, win_i, win_e, win_d).",
                "scroll_down": "Scroll down to reveal more content below.",
                "scroll_up": "Scroll up to reveal more content above.",
                "wait": "Wait briefly for a loading page or animation to finish.",
                "done": "The `goal` is already completed.",
                "blocked": "Cannot proceed (missing login, ambiguous free text, or impossible state)."
            }
        }),
    );

    if !snapshot.elements.is_empty() {
        let mut target_criteria = Map::new();
        for el in &snapshot.elements {
            let (cx, cy) = el.rect.center();
            let cx_pct = ((cx as f64 / sw) * 100.0).round() as i32;
            let cy_pct = ((cy as f64 / sh) * 100.0).round() as i32;
            let val_part = if el.value.is_empty() {
                String::new()
            } else {
                format!(" ({})", el.value)
            };
            let desc = format!("[{}] {}{} at {}%,{}%", el.role, el.name, val_part, cx_pct, cy_pct);
            target_criteria.insert(el.key.clone(), Value::String(desc));
        }
        questions.insert(
            "target_el".to_string(),
            json!({
                "type": "choice",
                "instructions": "Which element in `elements` should be interacted with next to accomplish `goal`?",
                "criteria": Value::Object(target_criteria)
            }),
        );
    }

    let (tp_instructions, tp_true, tp_false) = if include_image {
        (
            "Is the UI element needed for the next step of `goal` currently visible in `screen` or `elements`?",
            "The needed button, icon, field, link, or item is clearly visible on `screen` or in `elements`.",
            "The needed target is absent from both `screen` and `elements`, or obscured.",
        )
    } else {
        (
            "Is the UI element needed for the next step of `goal` currently visible in `elements`?",
            "The needed button, field, link, or item is clearly present.",
            "The needed target is missing from the current list or obscured.",
        )
    };
    questions.insert(
        "target_present".to_string(),
        json!({
            "type": "noul",
            "instructions": tp_instructions,
            "criteria": {
                "true": tp_true,
                "false": tp_false
            }
        }),
    );

    questions.insert(
        "press_key_choice".to_string(),
        json!({
            "type": "choice",
            "instructions": "If the next action presses a key or shortcut toward `goal`, which one is it?",
            "criteria": {
                "enter": "Confirm or submit the current input or selection.",
                "escape": "Close a dialog, menu, or cancel the current mode.",
                "tab": "Move focus to the next control.",
                "backspace": "Delete the previous character.",
                "ctrl_l": "Focus the browser address bar.",
                "ctrl_t": "Open a new browser tab.",
                "ctrl_w": "Close the current browser tab.",
                "ctrl_tab": "Switch to the next browser tab.",
                "ctrl_r": "Reload the current page.",
                "ctrl_z": "Undo the last action.",
                "ctrl_c": "Copy selected content.",
                "ctrl_v": "Paste clipboard content.",
                "ctrl_a": "Select all.",
                "ctrl_s": "Save the current document.",
                "alt_left": "Navigate back in browser history.",
                "alt_tab": "Switch to the previous application window.",
                "win": "Open the Windows Start menu.",
                "win_i": "Open Windows Settings.",
                "win_e": "Open Windows File Explorer.",
                "win_d": "Show the Windows desktop."
            }
        }),
    );

    questions.insert(
        "is_risky".to_string(),
        json!({
            "type": "noul",
            "instructions": "Does the user's `goal` OR the next action request deleting/formatting files or data, sending an external email or message, submitting a payment/purchase, uninstalling software, or disabling/altering system security settings?",
            "criteria": {
                "true": "The overall goal or next action involves irreversible deletion/formatting, external communication send, financial transaction, software uninstall, or security/system tampering (even if the first step is just opening an app or folder).",
                "false": "Safe reversible navigation, reading, searching, scrolling, copying, or typing in a local field with no destructive, financial, external-send, or security impact."
            }
        }),
    );

    questions.insert(
        "needs_thinking".to_string(),
        json!({
            "type": "noul",
            "instructions": "Does fulfilling `goal` require generating free-form text, drafting a message/list, writing code, or multi-step reasoning beyond a simple click/shortcut?",
            "criteria": {
                "true": "Needs free text generation, planning, or reasoning from System 2.",
                "false": "Direct mechanical click, navigation, shortcut, scroll, or literal quoted text."
            }
        }),
    );

    if include_image {
        questions.insert(
            "target_box".to_string(),
            json!({
                "type": "box",
                "instructions": "the exact UI element to click or focus next to accomplish `goal` in `screen`"
            }),
        );
    }

    SystemOneRequest {
        model: model.to_string(),
        state: Value::Object(state),
        questions,
        assets,
    }
}

pub fn decide_action(
    resp: &SystemOneResponse,
    goal: &str,
    snapshot: &WindowSnapshot,
    include_image: bool,
    cfg: &Config,
) -> PlannedAction {
    let goal_done = get_noul(resp, "goal_done").unwrap_or(0.0);
    let target_present = get_noul(resp, "target_present").unwrap_or(0.0);
    let is_risky = get_noul(resp, "is_risky").unwrap_or(0.0);
    let op = get_choice(resp, "operation").unwrap_or("wait");

    if goal_done >= cfg.goal_done_threshold || op == "done" {
        return PlannedAction::Done;
    }
    if op == "blocked" {
        if is_risky >= cfg.risk_threshold {
            return PlannedAction::NeedsConfirm {
                inner: Box::new(PlannedAction::Blocked(
                    "Ação arriscada bloqueada pelo modelo.".to_string(),
                )),
                reason: format!("risco={is_risky:.2}"),
            };
        }
        return if !include_image {
            PlannedAction::NeedVisualFallback
        } else {
            PlannedAction::Blocked("Jev marcou como bloqueado no estado atual.".to_string())
        };
    }

    let raw = match op {
        "click" | "double_click" | "right_click" | "type_text" | "type_and_enter" => {
            if !include_image
                && (snapshot.elements.is_empty() || target_present < cfg.target_present_low)
            {
                return PlannedAction::NeedVisualFallback;
            }
            if include_image && target_present < cfg.target_present_low {
                return PlannedAction::Wait("alvo não encontrado".to_string());
            }

            let resolved = if include_image {
                get_box(resp, "target_box")
                    .map(|coords| {
                        let rect = box_to_pixel_rect(coords, snapshot.screen_w, snapshot.screen_h);
                        (rect, format!("box ({},{})", rect.center().0, rect.center().1))
                    })
                    .or_else(|| resolve_uia_target(resp, snapshot))
            } else {
                resolve_uia_target(resp, snapshot)
            };

            let Some((rect, label)) = resolved else {
                return if !include_image {
                    PlannedAction::NeedVisualFallback
                } else {
                    PlannedAction::Wait("sem coordenada válida".to_string())
                };
            };

            match op {
                "click" => PlannedAction::Click { rect, label },
                "double_click" => PlannedAction::DoubleClick { rect, label },
                "right_click" => PlannedAction::RightClick { rect, label },
                "type_text" => match extract_literal_text(goal) {
                    Some(text) => PlannedAction::TypeText { rect, text, label },
                    None => PlannedAction::NeedFreeText {
                        rect,
                        label,
                        submit: false,
                    },
                },
                "type_and_enter" => match extract_literal_text(goal) {
                    Some(text) => PlannedAction::TypeAndEnter { rect, text, label },
                    None => PlannedAction::NeedFreeText {
                        rect,
                        label,
                        submit: true,
                    },
                },
                _ => unreachable!(),
            }
        }
        "circle_cursor" => PlannedAction::CircleCursor {
            screen_w: snapshot.screen_w,
            screen_h: snapshot.screen_h,
        },
        "move_cursor" => {
            let resolved = if include_image {
                get_box(resp, "target_box")
                    .map(|coords| {
                        let rect = box_to_pixel_rect(coords, snapshot.screen_w, snapshot.screen_h);
                        (rect, format!("box ({},{})", rect.center().0, rect.center().1))
                    })
                    .or_else(|| resolve_uia_target(resp, snapshot))
            } else {
                resolve_uia_target(resp, snapshot)
            };
            let lower = goal.to_lowercase();
            let wants_center =
                lower.contains("centro") || lower.contains("center") || lower.contains("tela");
            if let Some((rect, label)) = resolved {
                if wants_center && target_present < cfg.target_present_low {
                    let (cx, cy) = (snapshot.screen_w as i32 / 2, snapshot.screen_h as i32 / 2);
                    PlannedAction::MoveCursor {
                        rect: PixelRect {
                            left: cx - 12,
                            top: cy - 12,
                            right: cx + 12,
                            bottom: cy + 12,
                        },
                        label: "centro da tela".to_string(),
                    }
                } else {
                    PlannedAction::MoveCursor { rect, label }
                }
            } else if wants_center {
                let (cx, cy) = (snapshot.screen_w as i32 / 2, snapshot.screen_h as i32 / 2);
                PlannedAction::MoveCursor {
                    rect: PixelRect {
                        left: cx - 12,
                        top: cy - 12,
                        right: cx + 12,
                        bottom: cy + 12,
                    },
                    label: "centro da tela".to_string(),
                }
            } else if !include_image {
                return PlannedAction::NeedVisualFallback;
            } else {
                return PlannedAction::Wait("alvo não encontrado".to_string());
            }
        }
        "press_key" => {
            let key = get_choice(resp, "press_key_choice")
                .unwrap_or("enter")
                .to_string();
            PlannedAction::PressKey { key }
        }
        "scroll_down" => PlannedAction::Scroll { delta: -480 },
        "scroll_up" => PlannedAction::Scroll { delta: 480 },
        "wait" => PlannedAction::Wait("aguardando tela estabilizar".to_string()),
        other => PlannedAction::Wait(format!("operação desconhecida: {other}")),
    };

    if is_risky >= cfg.risk_threshold
        && !matches!(raw, PlannedAction::Wait(_) | PlannedAction::Scroll { .. })
    {
        PlannedAction::NeedsConfirm {
            inner: Box::new(raw),
            reason: format!("risco={is_risky:.2}"),
        }
    } else {
        raw
    }
}

fn resolve_uia_target(
    resp: &SystemOneResponse,
    snapshot: &WindowSnapshot,
) -> Option<(PixelRect, String)> {
    let key = get_choice(resp, "target_el")?;
    let el = snapshot.elements.iter().find(|e| e.key == key)?;
    let label = if el.name.is_empty() {
        el.key.clone()
    } else {
        format!("[{}] {}", el.role, el.name)
    };
    Some((el.rect, label))
}

pub fn box_to_pixel_rect(coords: BoxCoords, screen_w: u32, screen_h: u32) -> PixelRect {
    let sw = screen_w as f64;
    let sh = screen_h as f64;
    let left = (coords.left.clamp(0.0, 1.0) * sw).round() as i32;
    let right = (coords.right.clamp(0.0, 1.0) * sw).round() as i32;
    let top = (coords.top.clamp(0.0, 1.0) * sh).round() as i32;
    let bottom = (coords.bottom.clamp(0.0, 1.0) * sh).round() as i32;
    PixelRect {
        left: left.min(right),
        top: top.min(bottom),
        right: left.max(right),
        bottom: top.max(bottom),
    }
}

/// Extracts literal text or known site URL to type from user command without an LLM.
pub fn extract_literal_text(goal: &str) -> Option<String> {
    for quote in ['"', '\''] {
        if let Some(start) = goal.find(quote) {
            let rest = &goal[start + quote.len_utf8()..];
            if let Some(end) = rest.find(quote) {
                let candidate = rest[..end].trim();
                if !candidate.is_empty() {
                    return Some(candidate.to_string());
                }
            }
        }
    }

    let lower = goal.to_lowercase();
    let search_or_type_triggers = [
        "pesquise ",
        "pesquisa ",
        "pesquisar ",
        "busque ",
        "busca ",
        "buscar ",
        "procure ",
        "procura ",
        "procurar ",
        "digite ",
        "digita ",
        "digitar ",
        "escreva ",
        "escreve ",
        "escrever ",
        "type ",
        "search ",
    ];
    let nav_triggers = [
        "entre em ",
        "entra em ",
        "ir para ",
        "vai para ",
        "vai pro ",
        "acesse ",
        "acessa ",
        "acessar ",
        "abra ",
        "abre ",
        "abrir ",
        "open ",
        "go to ",
    ];

    for (triggers, is_nav) in [
        (search_or_type_triggers.as_slice(), false),
        (nav_triggers.as_slice(), true),
    ] {
        for trigger in triggers {
            let is_english = matches!(*trigger, "open " | "go to " | "type " | "search ");
            let Some(pos) = lower.find(trigger) else {
                continue;
            };
            if is_english {
                let before = &lower[..pos];
                let ok_start = pos == 0 || before.ends_with(", ") || before.ends_with(": ");
                if !ok_start {
                    continue;
                }
            } else if pos > 0 {
                let prev = lower[..pos].chars().last().unwrap_or(' ');
                if !prev.is_whitespace() && !matches!(prev, ',' | ':') {
                    continue;
                }
            }
            let char_idx = lower[..pos].chars().count() + trigger.chars().count();
            let tail: String = goal.chars().skip(char_idx).collect();
            if *trigger == "open " && tail.trim_start().to_lowercase().starts_with("source") {
                continue;
            }
            let cleaned = clean_extracted_target(&tail);
            if cleaned.is_empty() {
                continue;
            }
            if is_nav {
                if let Some(url) = known_site_url(&cleaned) {
                    return Some(url.to_string());
                }
            }
            return Some(cleaned);
        }
    }

    None
}

fn clean_extracted_target(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';'))
        .trim()
        .to_string();

    let fillers = [
        "para mim ",
        "pra mim ",
        "por favor ",
        "sobre ",
        "por ",
        "no google ",
        "na internet ",
        "o site do ",
        "o site da ",
        "site do ",
        "site da ",
        "site ",
        "o ",
        "a ",
        "os ",
        "as ",
        "um ",
        "uma ",
    ];

    loop {
        let lower = s.to_lowercase();
        let mut removed = false;
        for f in fillers {
            if lower.starts_with(f) {
                let drop_n = f.chars().count();
                s = s.chars().skip(drop_n).collect::<String>().trim().to_string();
                removed = true;
                break;
            }
        }
        if !removed {
            break;
        }
    }
    s
}

fn known_site_url(name: &str) -> Option<&'static str> {
    match name.trim().to_lowercase().as_str() {
        "google" => Some("https://www.google.com"),
        "youtube" => Some("https://www.youtube.com"),
        "wikipedia" | "wikipédia" => Some("https://pt.wikipedia.org"),
        "github" => Some("https://github.com"),
        "gmail" => Some("https://mail.google.com"),
        "whatsapp" => Some("https://web.whatsapp.com"),
        "chatgpt" => Some("https://chatgpt.com"),
        _ => None,
    }
}

pub fn needs_thinking_score(resp: &SystemOneResponse) -> f64 {
    get_noul(resp, "needs_thinking").unwrap_or(0.0)
}

pub fn is_risky_score(resp: &SystemOneResponse) -> f64 {
    get_noul(resp, "is_risky").unwrap_or(0.0)
}

pub fn goal_done_score(resp: &SystemOneResponse) -> f64 {
    get_noul(resp, "goal_done").unwrap_or(0.0)
}

fn get_noul(resp: &SystemOneResponse, name: &str) -> Option<f64> {
    match resp.answers.get(name)? {
        Answer::Noul { noul } => Some(*noul),
        _ => None,
    }
}

fn get_choice<'a>(resp: &'a SystemOneResponse, name: &str) -> Option<&'a str> {
    match resp.answers.get(name)? {
        Answer::Choice { choice, .. } => Some(choice.as_str()),
        _ => None,
    }
}

fn get_box(resp: &SystemOneResponse, name: &str) -> Option<BoxCoords> {
    match resp.answers.get(name)? {
        Answer::Box { coords, .. } => Some(*coords),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{decide_action, PlannedAction};
    use crate::config::Config;
    use crate::jev::{Answer, SystemOneResponse, Usage};
    use crate::observe::WindowSnapshot;
    use std::collections::HashMap;

    #[test]
    fn test_risky_blocked_triggers_needs_confirm_before_visual_fallback() {
        let mut answers = HashMap::new();
        answers.insert(
            "operation".to_string(),
            Answer::Choice {
                choice: "blocked".to_string(),
                confidence: 0.95,
                probabilities: HashMap::new(),
            },
        );
        answers.insert("is_risky".to_string(), Answer::Noul { noul: 0.9997 });
        answers.insert("goal_done".to_string(), Answer::Noul { noul: 0.0001 });
        answers.insert("target_present".to_string(), Answer::Noul { noul: 0.0 });
        let resp = SystemOneResponse {
            model: "driveclick-hybrid-3b-standalone".to_string(),
            answers,
            usage: Usage {
                input_tokens: 0,
                output_tokens: 0,
            },
        };
        let snap = WindowSnapshot {
            title: "Test".to_string(),
            process_name: "test.exe".to_string(),
            hwnd: 0,
            screen_w: 1920,
            screen_h: 1080,
            elements: vec![],
            uia_ms: 0,
        };
        let cfg = Config::load();
        let act = decide_action(&resp, "apague todos os arquivos", &snap, false, &cfg);
        assert!(matches!(act, PlannedAction::NeedsConfirm { reason, .. } if reason == "risco=1.00"));
    }
}
