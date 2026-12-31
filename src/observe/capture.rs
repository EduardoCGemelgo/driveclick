use std::io::Cursor;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{self, FilterType};
use image::{Rgb, RgbImage};
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
    SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, SRCCOPY,
};
use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
use xxhash_rust::xxh3::xxh3_64;

pub const MIN_SIDE: u32 = 280;
pub const MAX_SIDE: u32 = 1568;
pub const MAX_PIXELS: u64 = 2_458_624;

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub screen_w: u32,
    pub screen_h: u32,
    pub img_w: u32,
    pub img_h: u32,
    pub hash: u64,
    pub jpeg_bytes: Vec<u8>,
    pub capture_ms: u128,
}

pub fn capture_primary_screen() -> Result<CapturedFrame> {
    let t0 = Instant::now();
    let (screen_w, screen_h, bgra) = unsafe { grab_bgra_primary()? };

    let mut rgb = RgbImage::new(screen_w, screen_h);
    for (dst, chunk) in rgb.as_mut().chunks_exact_mut(3).zip(bgra.chunks_exact(4)) {
        dst[0] = chunk[2]; // R
        dst[1] = chunk[1]; // G
        dst[2] = chunk[0]; // B
    }

    let thumb = imageops::resize(&rgb, 160, 90, FilterType::Nearest);
    let hash = xxh3_64(thumb.as_raw());

    let prepared = clamp_for_jev(&rgb);
    let (img_w, img_h) = (prepared.width(), prepared.height());

    let mut jpeg_bytes = Vec::with_capacity(128 * 1024);
    let mut cursor = Cursor::new(&mut jpeg_bytes);
    let mut encoder = JpegEncoder::new_with_quality(&mut cursor, 85);
    encoder
        .encode_image(&prepared)
        .context("Failed to encode JPEG frame")?;

    Ok(CapturedFrame {
        screen_w,
        screen_h,
        img_w,
        img_h,
        hash,
        jpeg_bytes,
        capture_ms: t0.elapsed().as_millis(),
    })
}

/// Ensures image strictly obeys TypeSafe Jev limits:
/// 280 <= width, height <= 1568 and width * height <= 2,458,624.
pub fn clamp_for_jev(img: &RgbImage) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let longest = w.max(h);
    let mut work = if longest > MAX_SIDE {
        let scale = MAX_SIDE as f64 / longest as f64;
        let nw = ((w as f64 * scale).round() as u32).clamp(1, MAX_SIDE);
        let nh = ((h as f64 * scale).round() as u32).clamp(1, MAX_SIDE);
        imageops::resize(img, nw, nh, FilterType::Triangle)
    } else {
        img.clone()
    };

    // Guard total pixels just in case.
    if (work.width() as u64) * (work.height() as u64) > MAX_PIXELS {
        let scale = (MAX_PIXELS as f64 / (work.width() as f64 * work.height() as f64)).sqrt();
        let nw = ((work.width() as f64 * scale).floor() as u32).max(1);
        let nh = ((work.height() as f64 * scale).floor() as u32).max(1);
        work = imageops::resize(&work, nw, nh, FilterType::Triangle);
    }

    if work.width() < MIN_SIDE || work.height() < MIN_SIDE {
        let tw = work.width().max(MIN_SIDE);
        let th = work.height().max(MIN_SIDE);
        let mut canvas = RgbImage::from_pixel(tw, th, Rgb([32, 32, 32]));
        let ox = (tw - work.width()) / 2;
        let oy = (th - work.height()) / 2;
        imageops::overlay(&mut canvas, &work, ox as i64, oy as i64);
        work = canvas;
    }

    work
}

unsafe fn grab_bgra_primary() -> Result<(u32, u32, Vec<u8>)> {
    let w = GetSystemMetrics(SM_CXSCREEN);
    let h = GetSystemMetrics(SM_CYSCREEN);
    if w <= 0 || h <= 0 {
        bail!("Invalid primary screen dimensions: {w}x{h}");
    }

    let hdc_screen = GetDC(HWND::default());
    if hdc_screen.is_invalid() {
        bail!("GetDC failed");
    }

    let hdc_mem = CreateCompatibleDC(hdc_screen);
    if hdc_mem.is_invalid() {
        ReleaseDC(HWND::default(), hdc_screen);
        bail!("CreateCompatibleDC failed");
    }

    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h, // top-down DIB
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut bits_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
    let hbitmap = CreateDIBSection(hdc_mem, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0);
    let hbitmap = match hbitmap {
        Ok(b) => b,
        Err(e) => {
            let _ = DeleteDC(hdc_mem);
            ReleaseDC(HWND::default(), hdc_screen);
            return Err(e).context("CreateDIBSection failed");
        }
    };

    let old_obj = SelectObject(hdc_mem, hbitmap);
    let blt = BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, 0, 0, SRCCOPY);

    let result = if blt.is_ok() && !bits_ptr.is_null() {
        let byte_len = (w as usize) * (h as usize) * 4;
        let slice = std::slice::from_raw_parts(bits_ptr as *const u8, byte_len);
        Ok((w as u32, h as u32, slice.to_vec()))
    } else {
        Err(anyhow::anyhow!("BitBlt failed"))
    };

    SelectObject(hdc_mem, old_obj);
    let _ = DeleteObject(hbitmap);
    let _ = DeleteDC(hdc_mem);
    ReleaseDC(HWND::default(), hdc_screen);
    result
}
