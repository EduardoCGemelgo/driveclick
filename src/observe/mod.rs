pub mod capture;
pub mod dxgi;
pub mod skeleton;
pub mod uia;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl PixelRect {
    pub fn width(&self) -> i32 {
        (self.right - self.left).max(0)
    }

    pub fn height(&self) -> i32 {
        (self.bottom - self.top).max(0)
    }

    pub fn center(&self) -> (i32, i32) {
        (self.left + self.width() / 2, self.top + self.height() / 2)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiElement {
    pub key: String,
    pub index: usize,
    pub role: String,
    pub name: String,
    pub value: String,
    pub focused: bool,
    pub rect: PixelRect,
}

#[derive(Debug, Clone)]
pub struct WindowSnapshot {
    pub hwnd: isize,
    pub process_name: String,
    pub title: String,
    pub screen_w: u32,
    pub screen_h: u32,
    pub elements: Vec<UiElement>,
    pub uia_ms: u128,
}
