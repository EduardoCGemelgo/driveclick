use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, CreatePen, CreateSolidBrush, DeleteObject, DrawTextW, EndPaint, FillRect,
    FrameRect, InvalidateRect, RoundRect, SelectObject, SetBkMode, SetTextColor, DT_CENTER,
    DT_SINGLELINE, DT_VCENTER, PAINTSTRUCT, PS_SOLID, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetSystemMetrics, PostMessageW,
    PostQuitMessage, RegisterClassW, SetLayeredWindowAttributes, SetWindowDisplayAffinity,
    ShowWindow, TranslateMessage, GetMessageW, LWA_COLORKEY, MSG, SM_CXSCREEN, SM_CYSCREEN,
    SW_SHOWNOACTIVATE, WDA_EXCLUDEFROMCAPTURE, WM_DESTROY, WM_PAINT, WM_USER, WNDCLASSW,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::observe::PixelRect;

const COLOR_KEY: u32 = 0x00FF_00FF; // RGB(255, 0, 255) magenta transparency key
const WM_OVERLAY_UPDATE: u32 = WM_USER + 42;
const WM_OVERLAY_QUIT: u32 = WM_USER + 43;

#[derive(Debug, Clone, Default)]
struct OverlayState {
    highlight: Option<PixelRect>,
    status: String,
}

static STATE: OnceLock<Mutex<OverlayState>> = OnceLock::new();

pub struct OverlayHandle {
    hwnd: isize,
}

impl OverlayHandle {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<isize>();
        STATE.get_or_init(|| Mutex::new(OverlayState::default()));

        thread::spawn(move || unsafe {
            let hinst = GetModuleHandleW(None).unwrap_or_default();
            let class_name = w!("DriveClickOverlay");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinst.into(),
                lpszClassName: class_name,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);

            let w = GetSystemMetrics(SM_CXSCREEN).max(1);
            let h = GetSystemMetrics(SM_CYSCREEN).max(1);

            let hwnd = match CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE,
                class_name,
                w!("driveclick-hud"),
                WS_POPUP,
                0,
                0,
                w,
                h,
                HWND::default(),
                None,
                hinst,
                None,
            ) {
                Ok(h) => h,
                Err(_) => {
                    let _ = tx.send(0);
                    return;
                }
            };

            let _ = SetLayeredWindowAttributes(hwnd, COLORREF(COLOR_KEY), 255, LWA_COLORKEY);
            // Exclude HUD from GDI screen capture so the model never sees its own box.
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);

            let _ = tx.send(hwnd.0 as isize);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        });

        let hwnd = rx.recv().unwrap_or(0);
        Self { hwnd }
    }

    pub fn highlight(&self, rect: PixelRect, label: &str) {
        if let Some(m) = STATE.get() {
            if let Ok(mut s) = m.lock() {
                s.highlight = Some(rect);
                s.status = format!("DRIVECLICK | {label} | Esc x2 parar");
            }
        }
        self.trigger_repaint();
    }

    pub fn highlight_only(&self, rect: PixelRect) {
        if let Some(m) = STATE.get() {
            if let Ok(mut s) = m.lock() {
                s.highlight = Some(rect);
                s.status.clear();
            }
        }
        self.trigger_repaint();
    }

    pub fn status(&self, label: &str) {
        if let Some(m) = STATE.get() {
            if let Ok(mut s) = m.lock() {
                s.status = format!("DRIVECLICK | {label} | Esc x2 parar");
            }
        }
        self.trigger_repaint();
    }

    pub fn clear(&self) {
        if let Some(m) = STATE.get() {
            if let Ok(mut s) = m.lock() {
                s.highlight = None;
                s.status.clear();
            }
        }
        self.trigger_repaint();
    }

    fn trigger_repaint(&self) {
        if self.hwnd != 0 {
            unsafe {
                let _ = PostMessageW(
                    HWND(self.hwnd as *mut core::ffi::c_void),
                    WM_OVERLAY_UPDATE,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

impl Drop for OverlayHandle {
    fn drop(&mut self) {
        if self.hwnd != 0 {
            unsafe {
                let _ = PostMessageW(
                    HWND(self.hwnd as *mut core::ffi::c_void),
                    WM_OVERLAY_QUIT,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_OVERLAY_UPDATE => {
            let _ = InvalidateRect(hwnd, None, true);
            LRESULT(0)
        }
        WM_OVERLAY_QUIT => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let sw = GetSystemMetrics(SM_CXSCREEN).max(1);
            let sh = GetSystemMetrics(SM_CYSCREEN).max(1);

            let key_brush = CreateSolidBrush(COLORREF(COLOR_KEY));
            let full = RECT {
                left: 0,
                top: 0,
                right: sw,
                bottom: sh,
            };
            FillRect(hdc, &full, key_brush);
            let _ = DeleteObject(key_brush);

            let snapshot = STATE
                .get()
                .and_then(|m| m.lock().ok().map(|s| s.clone()))
                .unwrap_or_default();

            if let Some(r) = snapshot.highlight {
                // Draw 3px bright orange frame.
                let frame_brush = CreateSolidBrush(COLORREF(0x0028_6EFF)); // BGR for #FF6E28
                for pad in 0..3 {
                    let rc = RECT {
                        left: r.left - pad,
                        top: r.top - pad,
                        right: r.right + pad,
                        bottom: r.bottom + pad,
                    };
                    FrameRect(hdc, &rc, frame_brush);
                }
                let _ = DeleteObject(frame_brush);
            }

            if !snapshot.status.is_empty() {
                let pill_w = (sw / 2).clamp(320, 680);
                let pill_h = 34;
                let left = (sw - pill_w) / 2;
                let top = 14;
                let pill_brush = CreateSolidBrush(COLORREF(0x0020_1A16));
                let border_pen = CreatePen(PS_SOLID, 2, COLORREF(0x0028_6EFF));
                let old_brush = SelectObject(hdc, pill_brush);
                let old_pen = SelectObject(hdc, border_pen);
                let _ = RoundRect(hdc, left, top, left + pill_w, top + pill_h, 12, 12);
                SelectObject(hdc, old_brush);
                SelectObject(hdc, old_pen);
                let _ = DeleteObject(pill_brush);
                let _ = DeleteObject(border_pen);

                SetBkMode(hdc, TRANSPARENT);
                SetTextColor(hdc, COLORREF(0x00F5_F5F5));
                let mut text_rc = RECT {
                    left: left + 10,
                    top,
                    right: left + pill_w - 10,
                    bottom: top + pill_h,
                };
                let mut wide: Vec<u16> = snapshot.status.encode_utf16().collect();
                DrawTextW(
                    hdc,
                    &mut wide,
                    &mut text_rc,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
                let _ = PCWSTR::null();
            }

            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
