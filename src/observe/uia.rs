use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use anyhow::{Context, Result};
use windows::core::{w, BSTR, PWSTR, VARIANT};
use windows::Win32::Foundation::{CloseHandle, HWND, RECT};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationElement, UIA_ButtonControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_DataItemControlTypeId,
    UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_HyperlinkControlTypeId,
    UIA_ListItemControlTypeId, UIA_MenuBarControlTypeId, UIA_MenuItemControlTypeId,
    UIA_RadioButtonControlTypeId, UIA_SliderControlTypeId, UIA_SplitButtonControlTypeId,
    UIA_TabItemControlTypeId, UIA_TreeItemControlTypeId, UIA_ValueValuePropertyId,
};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetForegroundWindow, GetSystemMetrics, GetWindow, GetWindowRect, GetWindowTextW,
    GetWindowThreadProcessId, IsWindowVisible, GW_HWNDNEXT, SM_CXSCREEN, SM_CYSCREEN,
};

use super::{PixelRect, UiElement, WindowSnapshot};

const MAX_DEPTH: usize = 8;
const MAX_ELEMENTS: usize = 80;
const MAX_TASKBAR_DEPTH: usize = 10;
const MAX_TASKBAR_ELEMENTS: usize = 25;

pub fn screen_dimensions() -> (u32, u32) {
    unsafe {
        let w = GetSystemMetrics(SM_CXSCREEN).max(1) as u32;
        let h = GetSystemMetrics(SM_CYSCREEN).max(1) as u32;
        (w, h)
    }
}

pub fn ensure_com() {
    unsafe {
        // Ignore RPC_E_CHANGED_MODE if caller initialized STA on this thread.
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
}

pub fn snapshot_foreground() -> Result<WindowSnapshot> {
    let t0 = Instant::now();
    ensure_com();
    let (screen_w, screen_h) = screen_dimensions();

    let hwnd: HWND = find_target_foreground_window();
    let title = read_window_title(hwnd);
    let process_name = read_process_name(hwnd);
    if hwnd.0.is_null() {
        return Ok(WindowSnapshot {
            hwnd: 0,
            process_name,
            title,
            screen_w,
            screen_h,
            elements: Vec::new(),
            uia_ms: t0.elapsed().as_millis(),
        });
    }

    let automation: IUIAutomation =
        unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
            .context("Failed to create IUIAutomation")?;

    let root = unsafe { automation.ElementFromHandle(hwnd) }
        .context("Failed to read foreground window UIA root")?;

    let walker = unsafe { automation.ControlViewWalker() }
        .context("Failed to obtain ControlViewWalker")?;

    let mut elements = Vec::new();
    let mut used_keys: HashSet<String> = HashSet::new();

    let mut queue: VecDeque<(IUIAutomationElement, usize)> = VecDeque::new();
    queue.push_back((root, 0));

    while let Some((el, depth)) = queue.pop_front() {
        if elements.len() >= MAX_ELEMENTS {
            break;
        }

        if depth > 0 {
            let offscreen = unsafe { el.CurrentIsOffscreen() }
                .map(|b| b.as_bool())
                .unwrap_or(false);
            if !offscreen {
                if let Ok(rect) = unsafe { el.CurrentBoundingRectangle() } {
                    let px = rect_to_pixel(rect);
                    if px.width() >= 4 && px.height() >= 4 {
                        let ctype = unsafe { el.CurrentControlType() }.map(|c| c.0).unwrap_or(0);
                        let (is_interactive, role) = control_type_info(ctype);
                        let name = normalize_whitespace(&bstr_to_string(unsafe { el.CurrentName() }.ok()));
                        let value = normalize_whitespace(&read_value(&el));
                        let has_text = !name.is_empty() || !value.is_empty();

                        if is_interactive || (has_text && depth <= 5) {
                            let focused = unsafe { el.CurrentHasKeyboardFocus() }
                                .map(|b| b.as_bool())
                                .unwrap_or(false);
                            let idx = elements.len() + 1;
                            let key = make_unique_key(idx, role, &name, &mut used_keys);
                            elements.push(UiElement {
                                key,
                                index: idx,
                                role: role.to_string(),
                                name: truncate_chars(&name, 80),
                                value: truncate_chars(&value, 80),
                                focused,
                                rect: px,
                            });
                        }
                    }
                }
            }
        }

        if depth < MAX_DEPTH {
            if let Ok(mut child) = unsafe { walker.GetFirstChildElement(&el) } {
                loop {
                    queue.push_back((child.clone(), depth + 1));
                    match unsafe { walker.GetNextSiblingElement(&child) } {
                        Ok(next) => child = next,
                        Err(_) => break,
                    }
                }
            }
        }
    }

    // Also include Windows taskbar buttons so commands like "abra o X na barra de tarefas" work directly.
    let taskbar_hwnd = unsafe { FindWindowW(w!("Shell_TrayWnd"), None) }.unwrap_or_default();
    if !taskbar_hwnd.0.is_null() && taskbar_hwnd != hwnd {
        collect_taskbar_buttons(&automation, &walker, taskbar_hwnd, &mut elements, &mut used_keys);
    }

    Ok(WindowSnapshot {
        hwnd: hwnd.0 as isize,
        process_name,
        title,
        screen_w,
        screen_h,
        elements,
        uia_ms: t0.elapsed().as_millis(),
    })
}

fn read_process_name(hwnd: HWND) -> String {
    if hwnd.0.is_null() {
        return String::new();
    }
    let mut pid: u32 = 0;
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
    }
    if pid == 0 {
        return String::new();
    }
    let Ok(proc_handle) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) })
    else {
        return String::new();
    };
    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe {
        QueryFullProcessImageNameW(proc_handle, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
    };
    unsafe {
        let _ = CloseHandle(proc_handle);
    }
    if ok.is_err() || len == 0 {
        return String::new();
    }
    let full = String::from_utf16_lossy(&buf[..len as usize]);
    full.rsplit(['\\', '/']).next().unwrap_or(&full).to_string()
}

fn collect_taskbar_buttons(
    automation: &IUIAutomation,
    walker: &windows::Win32::UI::Accessibility::IUIAutomationTreeWalker,
    taskbar_hwnd: HWND,
    elements: &mut Vec<UiElement>,
    used_keys: &mut HashSet<String>,
) {
    let Ok(tb_root) = (unsafe { automation.ElementFromHandle(taskbar_hwnd) }) else {
        return;
    };
    let mut queue: VecDeque<(IUIAutomationElement, usize)> = VecDeque::new();
    queue.push_back((tb_root, 0));
    let mut tb_count = 0usize;

    while let Some((el, depth)) = queue.pop_front() {
        if tb_count >= MAX_TASKBAR_ELEMENTS {
            break;
        }
        if depth > 0 {
            let offscreen = unsafe { el.CurrentIsOffscreen() }
                .map(|b| b.as_bool())
                .unwrap_or(false);
            if !offscreen {
                let ctype = unsafe { el.CurrentControlType() }.map(|c| c.0).unwrap_or(0);
                if ctype == UIA_ButtonControlTypeId.0 {
                    if let Ok(rect) = unsafe { el.CurrentBoundingRectangle() } {
                        let px = rect_to_pixel(rect);
                        if px.width() >= 4 && px.height() >= 4 {
                            let name =
                                normalize_whitespace(&bstr_to_string(unsafe { el.CurrentName() }.ok()));
                            if !name.is_empty() {
                                tb_count += 1;
                                let idx = elements.len() + 1;
                                let key = make_prefixed_key(
                                    "tb",
                                    tb_count,
                                    "",
                                    &name,
                                    used_keys,
                                );
                                elements.push(UiElement {
                                    key,
                                    index: idx,
                                    role: "taskbar_button".to_string(),
                                    name: truncate_chars(&name, 80),
                                    value: String::new(),
                                    focused: false,
                                    rect: px,
                                });
                            }
                        }
                    }
                }
            }
        }
        if depth < MAX_TASKBAR_DEPTH {
            if let Ok(mut child) = unsafe { walker.GetFirstChildElement(&el) } {
                loop {
                    queue.push_back((child.clone(), depth + 1));
                    match unsafe { walker.GetNextSiblingElement(&child) } {
                        Ok(next) => child = next,
                        Err(_) => break,
                    }
                }
            }
        }
    }
}

pub fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find_target_foreground_window() -> HWND {
    let initial = unsafe { GetForegroundWindow() };
    if initial.0.is_null() {
        return initial;
    }
    let title = read_window_title(initial);
    if !is_own_window_title(&title) {
        return initial;
    }
    let mut cur = initial;
    for _ in 0..64 {
        let Ok(next) = (unsafe { GetWindow(cur, GW_HWNDNEXT) }) else {
            break;
        };
        if next.0.is_null() {
            break;
        }
        cur = next;
        if !unsafe { IsWindowVisible(cur) }.as_bool() {
            continue;
        }
        let t = read_window_title(cur);
        if t.is_empty() || is_own_window_title(&t) || t == "Program Manager" {
            continue;
        }
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(cur, &mut rect) }.is_ok()
            && (rect.right - rect.left) > 100
            && (rect.bottom - rect.top) > 100
        {
            return cur;
        }
    }
    initial
}

/// Fast Win32-only hint collector (<1 ms, zero UIA/COM) returning active process names
/// and short window title segments to bias Whisper / Qwen3-ASR hotwords.
pub fn active_hint_terms() -> Vec<String> {
    let mut terms = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let push_term = |raw: &str, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if out.len() >= 16 {
            return;
        }
        let cleaned = normalize_whitespace(raw)
            .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '-' && c != '_')
            .to_string();
        let len = cleaned.chars().count();
        if !(2..=36).contains(&len) {
            return;
        }
        let low = cleaned.to_lowercase();
        if matches!(
            low.as_str(),
            "driveclick"
                | "driveclick_app"
                | "driveclick-hud"
                | "explorer"
                | "applicationframehost"
                | "textinputhost"
                | "program manager"
                | "searchhost"
                | "startmenuexperiencehost"
                | "shellexperiencehost"
        ) {
            return;
        }
        if seen.insert(low) {
            out.push(cleaned);
        }
    };

    let mut cur = unsafe { GetForegroundWindow() };
    let mut scanned = 0usize;
    let mut added_active_title = false;
    while !cur.0.is_null() && scanned < 20 && terms.len() < 16 {
        scanned += 1;
        if unsafe { IsWindowVisible(cur) }.as_bool() {
            let title = read_window_title(cur);
            if !title.is_empty() && !is_own_window_title(&title) && title != "Program Manager" {
                let mut rect = RECT::default();
                let large_enough = unsafe { GetWindowRect(cur, &mut rect) }.is_ok()
                    && (rect.right - rect.left) > 100
                    && (rect.bottom - rect.top) > 100;
                if large_enough {
                    let proc_name = read_process_name(cur);
                    if let Some(stem) = proc_name.strip_suffix(".exe").or_else(|| proc_name.strip_suffix(".EXE")) {
                        push_term(stem, &mut terms, &mut seen);
                    } else if !proc_name.is_empty() {
                        push_term(&proc_name, &mut terms, &mut seen);
                    }
                    if !added_active_title {
                        for seg in title.split(&['-', '—', '–', '|'][..]) {
                            let s = seg.trim();
                            if s.chars().count() >= 2 && s.chars().count() <= 32 {
                                push_term(s, &mut terms, &mut seen);
                            }
                        }
                        added_active_title = true;
                    }
                }
            }
        }
        cur = match unsafe { GetWindow(cur, GW_HWNDNEXT) } {
            Ok(next) => next,
            Err(_) => break,
        };
    }

    terms
}

fn is_own_window_title(title: &str) -> bool {
    matches!(title, "DriveClick" | "driveclick-hud")
}

fn read_window_title(hwnd: HWND) -> String {
    if hwnd.0.is_null() {
        return String::new();
    }
    let mut buf = [0u16; 512];
    let len = unsafe { GetWindowTextW(hwnd, &mut buf) };
    if len <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buf[..len as usize])
}

fn rect_to_pixel(r: RECT) -> PixelRect {
    PixelRect {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}

fn bstr_to_string(b: Option<BSTR>) -> String {
    b.map(|s| s.to_string().trim().to_string())
        .unwrap_or_default()
}

fn read_value(el: &IUIAutomationElement) -> String {
    let Ok(var): Result<VARIANT, _> =
        (unsafe { el.GetCurrentPropertyValue(UIA_ValueValuePropertyId) })
    else {
        return String::new();
    };
    BSTR::try_from(&var)
        .map(|b| b.to_string().trim().to_string())
        .unwrap_or_default()
}

fn control_type_info(id: i32) -> (bool, &'static str) {
    if id == UIA_ButtonControlTypeId.0 {
        (true, "button")
    } else if id == UIA_EditControlTypeId.0 {
        (true, "edit")
    } else if id == UIA_HyperlinkControlTypeId.0 {
        (true, "link")
    } else if id == UIA_MenuItemControlTypeId.0 {
        (true, "menu_item")
    } else if id == UIA_TabItemControlTypeId.0 {
        (true, "tab")
    } else if id == UIA_CheckBoxControlTypeId.0 {
        (true, "checkbox")
    } else if id == UIA_RadioButtonControlTypeId.0 {
        (true, "radio")
    } else if id == UIA_ComboBoxControlTypeId.0 {
        (true, "combo")
    } else if id == UIA_ListItemControlTypeId.0 {
        (true, "list_item")
    } else if id == UIA_TreeItemControlTypeId.0 {
        (true, "tree_item")
    } else if id == UIA_DocumentControlTypeId.0 {
        (true, "document")
    } else if id == UIA_DataItemControlTypeId.0 {
        (true, "data_item")
    } else if id == UIA_MenuBarControlTypeId.0 {
        (true, "menu_bar")
    } else if id == UIA_SplitButtonControlTypeId.0 {
        (true, "split_button")
    } else if id == UIA_SliderControlTypeId.0 {
        (true, "slider")
    } else {
        (false, "text")
    }
}

pub fn make_unique_key(
    idx: usize,
    role: &str,
    name: &str,
    used: &mut HashSet<String>,
) -> String {
    make_prefixed_key("el", idx, role, name, used)
}

fn make_prefixed_key(
    prefix: &str,
    idx: usize,
    role: &str,
    name: &str,
    used: &mut HashSet<String>,
) -> String {
    let slug = ascii_snake_slug(name, 28);
    let base = match (role.is_empty(), slug.is_empty()) {
        (true, true) => format!("{prefix}_{idx:02}"),
        (true, false) => format!("{prefix}_{idx:02}_{slug}"),
        (false, true) => format!("{prefix}_{idx:02}_{role}"),
        (false, false) => format!("{prefix}_{idx:02}_{role}_{slug}"),
    };
    let mut key = truncate_chars(&base, 48);
    let mut suffix = 2usize;
    while used.contains(&key) {
        let sfx = format!("_{suffix}");
        let head = truncate_chars(&base, 48 - sfx.len());
        key = format!("{head}{sfx}");
        suffix += 1;
    }
    used.insert(key.clone());
    key
}

fn ascii_snake_slug(input: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_len));
    let mut prev_underscore = false;
    for ch in input.chars() {
        let mapped = match ch.to_ascii_lowercase() {
            'a'..='z' | '0'..='9' => Some(ch.to_ascii_lowercase()),
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => Some('a'),
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => Some('e'),
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => Some('i'),
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => Some('o'),
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => Some('u'),
            'ç' | 'Ç' => Some('c'),
            _ => None,
        };
        if let Some(c) = mapped {
            out.push(c);
            prev_underscore = false;
        } else if !out.is_empty() && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    out.trim_matches('_').to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}
