use std::mem::size_of;
use std::thread;
use std::time::Duration;

use anyhow::{bail, Result};
use windows::core::w;
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK,
    MOUSEEVENTF_WHEEL, MOUSEINPUT, VIRTUAL_KEY, VK_BACK, VK_CONTROL, VK_ESCAPE, VK_LEFT, VK_LWIN,
    VK_MENU, VK_RETURN, VK_TAB,
};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetForegroundWindow, GetSystemMetrics, GetWindowRect, GetWindowTextW,
    SetForegroundWindow, ShowWindow, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN, SW_HIDE, SW_SHOWNOACTIVATE,
};

pub const AGENT_EXTRA_INFO: usize = 0x4452_5643; // "DRVC"

/// Temporarily hides the floating `DriveClick` bar if `(x, y)` falls on top of it,
/// so clicks on browser tabs/address bars underneath always hit the real application.
pub fn with_bar_dodged<F: FnOnce() -> Result<()>>(x: i32, y: i32, f: F) -> Result<()> {
    let mut hid_hwnd: Option<HWND> = None;
    unsafe {
        if let Ok(bar_hwnd) = FindWindowW(None, w!("DriveClick")) {
            if !bar_hwnd.0.is_null() {
                let mut rect = RECT::default();
                if GetWindowRect(bar_hwnd, &mut rect).is_ok() {
                    const MARGIN: i32 = 6;
                    let inside = x >= rect.left - MARGIN
                        && x <= rect.right + MARGIN
                        && y >= rect.top - MARGIN
                        && y <= rect.bottom + MARGIN;
                    if inside {
                        let _ = ShowWindow(bar_hwnd, SW_HIDE);
                        hid_hwnd = Some(bar_hwnd);
                        thread::sleep(Duration::from_millis(25));
                    }
                }
            }
        }
    }

    let res = f();

    if let Some(bar_hwnd) = hid_hwnd {
        thread::sleep(Duration::from_millis(35));
        unsafe {
            let _ = ShowWindow(bar_hwnd, SW_SHOWNOACTIVATE);
        }
    }
    res
}

/// Restores focus to the underlying target window if `Skydive-Jev` currently holds focus,
/// so keyboard shortcuts go to the real app instead of the floating bar.
pub fn focus_window_if_bar_active(target_hwnd: isize) {
    if target_hwnd == 0 {
        return;
    }
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return;
        }
        let mut buf = [0u16; 128];
        let len = GetWindowTextW(fg, &mut buf);
        let title = if len > 0 {
            String::from_utf16_lossy(&buf[..len as usize])
        } else {
            String::new()
        };
        if title == "DriveClick" || title == "driveclick-hud" {
            let _ = SetForegroundWindow(HWND(target_hwnd as *mut core::ffi::c_void));
            thread::sleep(Duration::from_millis(70));
        }
    }
}

pub fn move_mouse(x: i32, y: i32) -> Result<()> {
    let (nx, ny) = to_virtual_abs(x, y);
    let inputs = [mouse_input(
        nx,
        ny,
        0,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )];
    send_inputs(&inputs)
}

pub fn circle_cursor(
    screen_w: u32,
    screen_h: u32,
    should_stop: impl Fn() -> bool,
) -> Result<()> {
    let cx = screen_w as f64 / 2.0;
    let cy = screen_h as f64 / 2.0;
    let radius = screen_w.min(screen_h) as f64 * 0.30;
    const STEPS: usize = 48;
    for i in 0..=STEPS {
        if should_stop() {
            break;
        }
        let angle = (i as f64 / STEPS as f64) * std::f64::consts::TAU;
        let x = (cx + radius * angle.cos()).round() as i32;
        let y = (cy + radius * angle.sin()).round() as i32;
        move_mouse(x, y)?;
        thread::sleep(Duration::from_millis(18));
    }
    Ok(())
}

pub fn click(x: i32, y: i32) -> Result<()> {
    with_bar_dodged(x, y, || {
        move_mouse(x, y)?;
        thread::sleep(Duration::from_millis(25));
        let inputs = [
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTDOWN),
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP),
        ];
        send_inputs(&inputs)
    })
}

pub fn double_click(x: i32, y: i32) -> Result<()> {
    with_bar_dodged(x, y, || {
        move_mouse(x, y)?;
        thread::sleep(Duration::from_millis(25));
        let click_once = [
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTDOWN),
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP),
        ];
        send_inputs(&click_once)?;
        thread::sleep(Duration::from_millis(60));
        send_inputs(&click_once)
    })
}

pub fn right_click(x: i32, y: i32) -> Result<()> {
    with_bar_dodged(x, y, || {
        move_mouse(x, y)?;
        thread::sleep(Duration::from_millis(25));
        let inputs = [
            mouse_input(0, 0, 0, MOUSEEVENTF_RIGHTDOWN),
            mouse_input(0, 0, 0, MOUSEEVENTF_RIGHTUP),
        ];
        send_inputs(&inputs)
    })
}

pub fn scroll(delta: i32) -> Result<()> {
    let inputs = [mouse_input(0, 0, delta as u32, MOUSEEVENTF_WHEEL)];
    send_inputs(&inputs)
}

pub fn type_unicode(text: &str) -> Result<()> {
    for unit in text.encode_utf16() {
        let pair = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: AGENT_EXTRA_INFO,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: AGENT_EXTRA_INFO,
                    },
                },
            },
        ];
        send_inputs(&pair)?;
        thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

pub fn press_key(key_name: &str) -> Result<()> {
    let seq: Vec<(VIRTUAL_KEY, bool)> = match key_name {
        "enter" => vec![(VK_RETURN, false), (VK_RETURN, true)],
        "escape" => vec![(VK_ESCAPE, false), (VK_ESCAPE, true)],
        "tab" => vec![(VK_TAB, false), (VK_TAB, true)],
        "backspace" => vec![(VK_BACK, false), (VK_BACK, true)],
        "win" => vec![(VK_LWIN, false), (VK_LWIN, true)],
        "ctrl_l" => combo(VK_CONTROL, VIRTUAL_KEY(b'L' as u16)),
        "ctrl_t" => combo(VK_CONTROL, VIRTUAL_KEY(b'T' as u16)),
        "ctrl_w" => combo(VK_CONTROL, VIRTUAL_KEY(b'W' as u16)),
        "ctrl_tab" => combo(VK_CONTROL, VK_TAB),
        "ctrl_r" => combo(VK_CONTROL, VIRTUAL_KEY(b'R' as u16)),
        "ctrl_z" => combo(VK_CONTROL, VIRTUAL_KEY(b'Z' as u16)),
        "ctrl_c" => combo(VK_CONTROL, VIRTUAL_KEY(b'C' as u16)),
        "ctrl_v" => combo(VK_CONTROL, VIRTUAL_KEY(b'V' as u16)),
        "ctrl_a" => combo(VK_CONTROL, VIRTUAL_KEY(b'A' as u16)),
        "ctrl_s" => combo(VK_CONTROL, VIRTUAL_KEY(b'S' as u16)),
        "alt_tab" => combo(VK_MENU, VK_TAB),
        "alt_left" => combo(VK_MENU, VK_LEFT),
        "win_i" => combo(VK_LWIN, VIRTUAL_KEY(b'I' as u16)),
        "win_e" => combo(VK_LWIN, VIRTUAL_KEY(b'E' as u16)),
        "win_d" => combo(VK_LWIN, VIRTUAL_KEY(b'D' as u16)),
        other => bail!("Tecla não suportada: {other}"),
    };

    let inputs: Vec<INPUT> = seq
        .into_iter()
        .map(|(vk, key_up)| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: 0,
                    dwFlags: if key_up {
                        KEYEVENTF_KEYUP
                    } else {
                        Default::default()
                    },
                    time: 0,
                    dwExtraInfo: AGENT_EXTRA_INFO,
                },
            },
        })
        .collect();
    send_inputs(&inputs)
}

fn combo(modifier: VIRTUAL_KEY, key: VIRTUAL_KEY) -> Vec<(VIRTUAL_KEY, bool)> {
    vec![
        (modifier, false),
        (key, false),
        (key, true),
        (modifier, true),
    ]
}

fn to_virtual_abs(x: i32, y: i32) -> (i32, i32) {
    unsafe {
        let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1) - 1;
        let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1) - 1;
        let nx = (((x - vx) as f64 * 65535.0) / vw.max(1) as f64).round() as i32;
        let ny = (((y - vy) as f64 * 65535.0) / vh.max(1) as f64).round() as i32;
        (nx.clamp(0, 65535), ny.clamp(0, 65535))
    }
}

fn mouse_input(
    dx: i32,
    dy: i32,
    mouse_data: u32,
    flags: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS,
) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: mouse_data,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: AGENT_EXTRA_INFO,
            },
        },
    }
}

fn send_inputs(inputs: &[INPUT]) -> Result<()> {
    let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        bail!("SendInput enviou {sent}/{} eventos", inputs.len());
    }
    Ok(())
}
