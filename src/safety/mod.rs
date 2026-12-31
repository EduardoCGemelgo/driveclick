use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use windows::core::{PCWSTR, w};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::Input::KeyboardAndMouse::VK_ESCAPE;
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, MessageBoxW, SetWindowsHookExW,
    TranslateMessage, UnhookWindowsHookEx, HHOOK, IDYES, KBDLLHOOKSTRUCT, MB_ICONWARNING,
    MB_SYSTEMMODAL, MB_TOPMOST, MB_YESNO, MSG, MSLLHOOKSTRUCT, WH_KEYBOARD_LL, WH_MOUSE_LL,
    WM_KEYDOWN, WM_MOUSEMOVE, WM_SYSKEYDOWN,
};

use crate::act::AGENT_EXTRA_INFO;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static PAUSED: AtomicBool = AtomicBool::new(false);
static KILLED: AtomicBool = AtomicBool::new(false);
static LAST_ESC_MS: AtomicU64 = AtomicU64::new(0);
static LAST_MOUSE_X: AtomicI32 = AtomicI32::new(i32::MIN);
static LAST_MOUSE_Y: AtomicI32 = AtomicI32::new(i32::MIN);

const DOUBLE_ESC_MS: u64 = 900;
const MOUSE_TAKEOVER_PX: i32 = 12;

pub struct SafetyGuard;

impl SafetyGuard {
    pub fn spawn() -> Self {
        reset_flags();
        thread::spawn(|| unsafe {
            let h_mouse: HHOOK =
                match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), HINSTANCE::default(), 0) {
                    Ok(h) => h,
                    Err(_) => return,
                };
            let h_kbd: HHOOK =
                match SetWindowsHookExW(WH_KEYBOARD_LL, Some(kbd_proc), HINSTANCE::default(), 0) {
                    Ok(h) => h,
                    Err(_) => {
                        let _ = UnhookWindowsHookEx(h_mouse);
                        return;
                    }
                };

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            let _ = UnhookWindowsHookEx(h_mouse);
            let _ = UnhookWindowsHookEx(h_kbd);
        });
        Self
    }

    pub fn set_active(&self, active: bool) {
        LAST_MOUSE_X.store(i32::MIN, Ordering::SeqCst);
        LAST_MOUSE_Y.store(i32::MIN, Ordering::SeqCst);
        ACTIVE.store(active, Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        PAUSED.load(Ordering::SeqCst)
    }

    pub fn is_killed(&self) -> bool {
        KILLED.load(Ordering::SeqCst)
    }

    pub fn clear_pause(&self) {
        PAUSED.store(false, Ordering::SeqCst);
    }

    pub fn confirm_risky(&self, summary: &str) -> bool {
        let was_active = ACTIVE.swap(false, Ordering::SeqCst);
        let text: Vec<u16> = format!(
            "Ação potencialmente arriscada detectada:\n\n{summary}\n\nPermitir execução?"
        )
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
        let res = unsafe {
            MessageBoxW(
                HWND::default(),
                PCWSTR(text.as_ptr()),
                w!("DriveClick — confirmação"),
                MB_YESNO | MB_ICONWARNING | MB_TOPMOST | MB_SYSTEMMODAL,
            )
        };
        LAST_MOUSE_X.store(i32::MIN, Ordering::SeqCst);
        LAST_MOUSE_Y.store(i32::MIN, Ordering::SeqCst);
        ACTIVE.store(was_active, Ordering::SeqCst);
        res == IDYES
    }
}

pub fn reset_flags() {
    ACTIVE.store(false, Ordering::SeqCst);
    PAUSED.store(false, Ordering::SeqCst);
    KILLED.store(false, Ordering::SeqCst);
    LAST_ESC_MS.store(0, Ordering::SeqCst);
    LAST_MOUSE_X.store(i32::MIN, Ordering::SeqCst);
    LAST_MOUSE_Y.store(i32::MIN, Ordering::SeqCst);
}

unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 && ACTIVE.load(Ordering::Relaxed) && wparam.0 as u32 == WM_MOUSEMOVE {
        let info = *(lparam.0 as *const MSLLHOOKSTRUCT);
        if info.dwExtraInfo != AGENT_EXTRA_INFO {
            let lx = LAST_MOUSE_X.swap(info.pt.x, Ordering::SeqCst);
            let ly = LAST_MOUSE_Y.swap(info.pt.y, Ordering::SeqCst);
            if lx != i32::MIN && ly != i32::MIN {
                let dx = (info.pt.x - lx).abs();
                let dy = (info.pt.y - ly).abs();
                if dx > MOUSE_TAKEOVER_PX || dy > MOUSE_TAKEOVER_PX {
                    PAUSED.store(true, Ordering::SeqCst);
                }
            }
        }
    }
    CallNextHookEx(HHOOK::default(), code, wparam, lparam)
}

unsafe extern "system" fn kbd_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let msg = wparam.0 as u32;
        if msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN {
            let info = *(lparam.0 as *const KBDLLHOOKSTRUCT);
            if info.dwExtraInfo != AGENT_EXTRA_INFO {
                if info.vkCode == VK_ESCAPE.0 as u32 {
                    let now = now_ms();
                    let prev = LAST_ESC_MS.swap(now, Ordering::SeqCst);
                    if prev > 0 && now.saturating_sub(prev) <= DOUBLE_ESC_MS {
                        KILLED.store(true, Ordering::SeqCst);
                    }
                } else if ACTIVE.load(Ordering::Relaxed) {
                    PAUSED.store(true, Ordering::SeqCst);
                }
            }
        }
    }
    CallNextHookEx(HHOOK::default(), code, wparam, lparam)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
