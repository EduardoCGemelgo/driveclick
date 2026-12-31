use std::time::Instant;

use anyhow::{Context, Result};
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION,
};
use windows::Win32::Graphics::Dxgi::{
    IDXGIAdapter, IDXGIDevice, IDXGIOutput, IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
    DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
};

use super::PixelRect;

#[derive(Debug, Clone)]
pub struct FrameDelta {
    pub changed: bool,
    pub dirty_rects: Vec<PixelRect>,
    pub dirty_area_pct: f32,
    pub elapsed_ms: u128,
}

pub struct DxgiWatcher {
    _device: ID3D11Device,
    duplication: IDXGIOutputDuplication,
    pub screen_w: u32,
    pub screen_h: u32,
}

impl DxgiWatcher {
    /// Initializes DXGI Desktop Duplication on primary output 0 for GPU-backed dirty-rect deltas.
    pub fn new() -> Result<Self> {
        unsafe {
            let mut device: Option<ID3D11Device> = None;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
            .context("D3D11CreateDevice falhou")?;
            let device = device.context("ID3D11Device nulo")?;

            let dxgi_device: IDXGIDevice = device.cast().context("cast IDXGIDevice falhou")?;
            let adapter: IDXGIAdapter = dxgi_device
                .GetAdapter()
                .context("GetAdapter falhou")?;
            let output: IDXGIOutput = adapter
                .EnumOutputs(0)
                .context("EnumOutputs(0) falhou")?;
            let desc = output.GetDesc().context("IDXGIOutput::GetDesc falhou")?;
            let screen_w = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left).max(1) as u32;
            let screen_h = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top).max(1) as u32;

            let output1: IDXGIOutput1 = output.cast().context("cast IDXGIOutput1 falhou")?;
            let duplication = output1
                .DuplicateOutput(&device)
                .context("DuplicateOutput falhou (sessão remota/permissão/GPU)")?;

            Ok(Self {
                _device: device,
                duplication,
                screen_w,
                screen_h,
            })
        }
    }

    pub fn poll_dirty_rects(&mut self, timeout_ms: u32) -> Result<FrameDelta> {
        let t0 = Instant::now();
        unsafe {
            let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut resource: Option<IDXGIResource> = None;
            let res = self
                .duplication
                .AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource);

            match res {
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                    return Ok(FrameDelta {
                        changed: false,
                        dirty_rects: Vec::new(),
                        dirty_area_pct: 0.0,
                        elapsed_ms: t0.elapsed().as_millis(),
                    });
                }
                Err(e) => return Err(e).context("AcquireNextFrame falhou"),
                Ok(()) => {}
            }

            let mut dirty_rects = Vec::new();
            if frame_info.TotalMetadataBufferSize > 0 {
                let cap_bytes = frame_info.TotalMetadataBufferSize as usize;
                let max_rects = (cap_bytes / std::mem::size_of::<RECT>()).max(1);
                let mut raw_rects = vec![RECT::default(); max_rects];
                let mut needed = 0u32;
                let byte_cap = (max_rects * std::mem::size_of::<RECT>()) as u32;
                if self
                    .duplication
                    .GetFrameDirtyRects(byte_cap, raw_rects.as_mut_ptr(), &mut needed)
                    .is_ok()
                {
                    let count = (needed as usize) / std::mem::size_of::<RECT>();
                    for r in raw_rects.into_iter().take(count) {
                        if r.right > r.left && r.bottom > r.top {
                            dirty_rects.push(PixelRect {
                                left: r.left,
                                top: r.top,
                                right: r.right,
                                bottom: r.bottom,
                            });
                        }
                    }
                }
            }

            let _ = resource;
            let _ = self.duplication.ReleaseFrame();
            let dirty_area_pct = dirty_area_percent(&dirty_rects, self.screen_w, self.screen_h);
            Ok(FrameDelta {
                changed: !dirty_rects.is_empty(),
                dirty_rects,
                dirty_area_pct,
                elapsed_ms: t0.elapsed().as_millis(),
            })
        }
    }
}

pub fn merge_dirty_rects(rects: &[PixelRect], screen_w: u32, screen_h: u32) -> Option<PixelRect> {
    if rects.is_empty() || screen_w == 0 || screen_h == 0 {
        return None;
    }
    let mut left = i32::MAX;
    let mut top = i32::MAX;
    let mut right = i32::MIN;
    let mut bottom = i32::MIN;
    for r in rects {
        left = left.min(r.left.clamp(0, screen_w as i32));
        top = top.min(r.top.clamp(0, screen_h as i32));
        right = right.max(r.right.clamp(0, screen_w as i32));
        bottom = bottom.max(r.bottom.clamp(0, screen_h as i32));
    }
    if right <= left || bottom <= top {
        return None;
    }
    Some(PixelRect {
        left,
        top,
        right,
        bottom,
    })
}

pub fn dirty_area_percent(rects: &[PixelRect], screen_w: u32, screen_h: u32) -> f32 {
    let total = (screen_w as f64) * (screen_h as f64);
    if total <= 0.0 || rects.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for r in rects {
        let w = (r.right.clamp(0, screen_w as i32) - r.left.clamp(0, screen_w as i32)).max(0) as f64;
        let h = (r.bottom.clamp(0, screen_h as i32) - r.top.clamp(0, screen_h as i32)).max(0) as f64;
        sum += w * h;
    }
    ((sum / total) * 100.0).clamp(0.0, 100.0) as f32
}

#[cfg(test)]
mod tests {
    use super::{dirty_area_percent, merge_dirty_rects};
    use crate::observe::PixelRect;

    #[test]
    fn test_merge_and_area_dirty_rects() {
        assert!(merge_dirty_rects(&[], 1920, 1080).is_none());
        let rects = vec![
            PixelRect {
                left: 100,
                top: 100,
                right: 300,
                bottom: 200,
            },
            PixelRect {
                left: 250,
                top: 150,
                right: 500,
                bottom: 300,
            },
        ];
        let merged = merge_dirty_rects(&rects, 1920, 1080).unwrap();
        assert_eq!(merged.left, 100);
        assert_eq!(merged.top, 100);
        assert_eq!(merged.right, 500);
        assert_eq!(merged.bottom, 300);

        let pct = dirty_area_percent(&rects, 1000, 1000);
        // 200*100 + 250*150 = 20000 + 37500 = 57500 / 1_000_000 = 5.75%
        assert!((pct - 5.75).abs() < 0.01);
    }
}
