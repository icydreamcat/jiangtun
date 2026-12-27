//! Engine-agnostic JIANGTUN v1 visual perception protocol, L0-L3 observation
//! state machine, and deterministic `classical-v0` saliency backend.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Current canonical schema version for [`PerceptionSnapshot`].
pub const PERCEPTION_SCHEMA_VERSION: u32 = 1;

#[cfg(feature = "onnx")]
pub mod onnx;
#[cfg(feature = "onnx")]
pub use onnx::OnnxPerceptionBackend;
const MAX_WORKING_SIDE: usize = 128;
const MAX_SNAPSHOT_HISTORY: usize = 16;
const MAX_SCANPATH_LEN: usize = 8;
const HOTSPOT_CELL: usize = 16;
const MAX_HOTSPOTS: usize = 3;

/// Error type returned by perception parsing, validation, and observation calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerceptionError(pub String);

impl fmt::Display for PerceptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PerceptionError {}

/// Convenience result alias using [`PerceptionError`].
pub type Result<T> = std::result::Result<T, PerceptionError>;

/// Engine-agnostic canvas specification passed to a [`PerceptionPort`].
#[derive(Debug, Clone)]
pub struct CanvasSpec {
    pub width: u32,
    pub height: u32,
    pub background: String,
}

/// Engine-agnostic projected layer bounding box and basic metadata.
#[derive(Debug, Clone)]
pub struct LayerBox {
    pub id: String,
    pub kind: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub fill: Option<String>,
    pub is_media: bool,
}

/// Round finite floats to 4 decimal places for Prefix KV Cache stability.
#[inline]
pub fn round4(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let rounded = (v * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Parse `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` (leading `#` optional).
pub fn parse_hex_rgba(input: &str) -> Result<[u8; 4]> {
    let s = input.trim().trim_start_matches('#');
    let (rgb, alpha) = match s.len() {
        3 => {
            let r = hex_short(&s[0..1])?;
            let g = hex_short(&s[1..2])?;
            let b = hex_short(&s[2..3])?;
            ([r, g, b], 255)
        }
        4 => {
            let r = hex_short(&s[0..1])?;
            let g = hex_short(&s[1..2])?;
            let b = hex_short(&s[2..3])?;
            let a = hex_short(&s[3..4])?;
            ([r, g, b], a)
        }
        6 => {
            let r = hex_pair(&s[0..2])?;
            let g = hex_pair(&s[2..4])?;
            let b = hex_pair(&s[4..6])?;
            ([r, g, b], 255)
        }
        8 => {
            let r = hex_pair(&s[0..2])?;
            let g = hex_pair(&s[2..4])?;
            let b = hex_pair(&s[4..6])?;
            let a = hex_pair(&s[6..8])?;
            ([r, g, b], a)
        }
        _ => {
            return Err(PerceptionError(format!(
                "\"{input}\" is not #RGB, #RRGGBB or #RRGGBBAA"
            )));
        }
    };
    Ok([rgb[0], rgb[1], rgb[2], alpha])
}

fn hex_pair(s: &str) -> Result<u8> {
    u8::from_str_radix(s, 16)
        .map_err(|_| PerceptionError(format!("\"{s}\" is not a hex byte")))
}

fn hex_short(s: &str) -> Result<u8> {
    let c = s
        .chars()
        .next()
        .ok_or_else(|| PerceptionError("empty hex digit".to_string()))?;
    let pair = format!("{c}{c}");
    hex_pair(&pair)
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Compute WCAG relative luminance in `[0, 1]` for a hex color string.
pub fn relative_luminance(hex: &str) -> Option<f32> {
    let [r, g, b, _] = parse_hex_rgba(hex).ok()?;
    let rl = srgb_to_linear(r as f32 / 255.0);
    let gl = srgb_to_linear(g as f32 / 255.0);
    let bl = srgb_to_linear(b as f32 / 255.0);
    Some(0.2126 * rl + 0.7152 * gl + 0.0722 * bl)
}

/// One stop in an expected visual scanpath ("Mountain").
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountainStop {
    pub subject_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_band: Option<String>,
}

/// Expected attention path ("Mountain") for alignment checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountainExpectation {
    pub expected_path: Vec<MountainStop>,
}

impl MountainExpectation {
    /// Parse from either `{"expected_path": [...]}` or a raw JSON array of
    /// strings / objects (`subject_id` or `id`, optional `weight_band`).
    pub fn from_value(value: &Value) -> Result<Self> {
        let items = if let Some(arr) = value.as_array() {
            arr
        } else if let Some(arr) = value.get("expected_path").and_then(Value::as_array) {
            arr
        } else {
            return Err(PerceptionError(
                "mountain expectation must be an array or an object with \"expected_path\""
                    .to_string(),
            ));
        };

        let mut expected_path = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            match item {
                Value::String(id) => {
                    let trimmed = id.trim();
                    if trimmed.is_empty() {
                        return Err(PerceptionError(format!(
                            "mountain stop {idx} has empty subject_id"
                        )));
                    }
                    expected_path.push(MountainStop {
                        subject_id: trimmed.to_string(),
                        weight_band: None,
                    });
                }
                Value::Object(map) => {
                    let id = map
                        .get("subject_id")
                        .or_else(|| map.get("id"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            PerceptionError(format!(
                                "mountain stop {idx} requires non-empty string subject_id or id"
                            ))
                        })?;
                    let weight_band = map
                        .get("weight_band")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string);
                    expected_path.push(MountainStop {
                        subject_id: id.to_string(),
                        weight_band,
                    });
                }
                _ => {
                    return Err(PerceptionError(format!(
                        "mountain stop {idx} must be a string or object"
                    )));
                }
            }
        }
        Ok(Self { expected_path })
    }
}

/// Measured perceptual properties for one normalized canvas region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionObservation {
    pub id: String,
    pub kind: String,
    /// Normalized `[x, y, w, h]` in `[0, 1]`.
    pub bbox: [f32; 4],
    pub weight: f32,
    #[serde(default)]
    pub weight_pct: u8,
    #[serde(default)]
    pub driver: String,
    #[serde(default)]
    pub zone: String,
    pub density: f32,
    pub orientation: String,
}

/// Compact color-atmosphere summary computed from non-background pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ColorFeeling {
    pub temp: String,
    pub sat_pct: u8,
    pub dominant: Vec<(String, u8)>,
    pub pop_regions: Vec<String>,
    pub clash_pairs: Vec<[String; 2]>,
}

/// Compact visual-hierarchy summary derived from scanpath weight tiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct HierarchyFeeling {
    pub tiers: Vec<Vec<String>>,
    pub separation_pct: u8,
    pub flat_pairs: Vec<[String; 2]>,
}

/// Multi-horizon viewing scanpath (`1s` glance, `3s` focus, `7s` full scan).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TemporalHorizons {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h1s: Vec<(String, u8)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h3s: Vec<(String, u8)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h7s: Vec<(String, u8)>,
}

/// Real-time streaming video/motion diagnostics from the biomimetic eye.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MotionFeeling {
    pub status: String,
    pub delta_pct: u8,
    pub whiplash_pct: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moving_regions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unread_regions: Vec<String>,
    #[serde(default)]
    pub dead_zone: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub saccades: Vec<String>,
}

/// Directed transition probability between two regions in the attention graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanpathTransition {
    pub from: String,
    pub to: String,
    pub prob: f32,
}

/// Alignment report comparing predicted scanpath against a [`MountainExpectation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MountainAlignment {
    pub first_fixation_match: bool,
    pub expected_first: Option<String>,
    pub predicted_first: Option<String>,
    pub order_correlation: f32,
    pub max_drift_region: Option<String>,
    pub summary: String,
}

/// Canonical, deterministic perceptual snapshot of one rendered frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptionSnapshot {
    pub schema_version: u32,
    pub backend: String,
    pub doc_revision: u64,
    pub obs_version: u64,
    pub width: u32,
    pub height: u32,
    pub regions: Vec<RegionObservation>,
    pub scanpath: Vec<String>,
    pub transitions: Vec<ScanpathTransition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment: Option<MountainAlignment>,
    #[serde(default)]
    pub info_density_pct: u8,
    #[serde(default)]
    pub clutter_pct: u8,
    #[serde(default)]
    pub crowded_regions: Vec<String>,
    #[serde(default)]
    pub quiet_zones: Vec<String>,
    #[serde(default)]
    pub color_feel: ColorFeeling,
    #[serde(default)]
    pub hierarchy_feel: HierarchyFeeling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizons: Option<TemporalHorizons>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_feel: Option<MotionFeeling>,
}

/// Compact incremental diff between two [`PerceptionSnapshot`] versions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptionDelta {
    pub base: u64,
    pub version: u64,
    pub doc_revision: u64,
    pub delta: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<String>,
    pub scanpath_changed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scanpath: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment: Option<MountainAlignment>,
}

/// L0-L3 observation decision returned by [`ObservationStore::record_and_decide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationDecision {
    pub level: String,
    pub wake_agent: bool,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_version: Option<u64>,
    pub version: u64,
    pub doc_revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<PerceptionDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<PerceptionSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roi_hint: Option<[f32; 4]>,
}

/// Input frame and engine-agnostic scene context passed to a [`PerceptionPort`].
pub struct PerceptionInput<'a> {
    pub canvas: CanvasSpec,
    pub layers: &'a [LayerBox],
    pub doc_revision: u64,
    pub rgba: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub mountain: Option<&'a MountainExpectation>,
}

/// Pluggable visual perception backend contract.
pub trait PerceptionPort: Send + Sync {
    fn backend(&self) -> &'static str;
    fn observe(&self, input: &PerceptionInput<'_>) -> Result<PerceptionSnapshot>;
}

/// Classical CPU saliency + structure-tensor perception backend (`classical-v0`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ClassicalPerceptionBackend;

pub(crate) struct WorkingGrid {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) r: Vec<f32>,
    pub(crate) g: Vec<f32>,
    pub(crate) b: Vec<f32>,
    lum: Vec<f32>,
    rg: Vec<f32>,
    by: Vec<f32>,
}

struct SaliencyMaps {
    sal: Vec<f32>,
    luma_sal: Vec<f32>,
    chroma_sal: Vec<f32>,
    edge_sal: Vec<f32>,
    energy: Vec<f32>,
    jxx: Vec<f32>,
    jyy: Vec<f32>,
    jxy: Vec<f32>,
}

impl WorkingGrid {
    pub(crate) fn from_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PerceptionError(
                "perception input frame must have non-zero width and height".to_string(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| PerceptionError("frame byte size overflow".to_string()))?;
        if rgba.len() < expected {
            return Err(PerceptionError(format!(
                "perception rgba buffer too short: got {}, expected at least {expected}",
                rgba.len()
            )));
        }

        let src_w = width as usize;
        let src_h = height as usize;
        let long_side = src_w.max(src_h);
        let scale = if long_side > MAX_WORKING_SIDE {
            MAX_WORKING_SIDE as f32 / long_side as f32
        } else {
            1.0
        };
        let gw = ((src_w as f32 * scale).round() as usize).clamp(1, MAX_WORKING_SIDE);
        let gh = ((src_h as f32 * scale).round() as usize).clamp(1, MAX_WORKING_SIDE);

        let mut rr = vec![0.0f32; gw * gh];
        let mut gg = vec![0.0f32; gw * gh];
        let mut bb = vec![0.0f32; gw * gh];
        let mut lum = vec![0.0f32; gw * gh];
        let mut rg = vec![0.0f32; gw * gh];
        let mut by = vec![0.0f32; gw * gh];

        for gy in 0..gh {
            let y0 = (gy * src_h) / gh;
            let y1 = (((gy + 1) * src_h) / gh).max(y0 + 1).min(src_h);
            for gx in 0..gw {
                let x0 = (gx * src_w) / gw;
                let x1 = (((gx + 1) * src_w) / gw).max(x0 + 1).min(src_w);

                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut count = 0.0f32;
                for sy in y0..y1 {
                    let row = sy * src_w * 4;
                    for sx in x0..x1 {
                        let i = row + sx * 4;
                        let a = rgba[i + 3] as f32 / 255.0;
                        let r = (rgba[i] as f32 / 255.0) * a;
                        let g = (rgba[i + 1] as f32 / 255.0) * a;
                        let b = (rgba[i + 2] as f32 / 255.0) * a;
                        sr += r;
                        sg += g;
                        sb += b;
                        count += 1.0;
                    }
                }
                let inv = if count > 0.0 { 1.0 / count } else { 0.0 };
                let r = sr * inv;
                let g = sg * inv;
                let b = sb * inv;
                let idx = gy * gw + gx;
                rr[idx] = r;
                gg[idx] = g;
                bb[idx] = b;
                lum[idx] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                rg[idx] = r - g;
                by[idx] = b - 0.5 * (r + g);
            }
        }

        Ok(Self {
            w: gw,
            h: gh,
            r: rr,
            g: gg,
            b: bb,
            lum,
            rg,
            by,
        })
    }
}

fn box_blur_separable(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];

    // Horizontal pass with clamping borders.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut sum = 0.0f32;
            for kx in x0..=x1 {
                sum += src[row + kx];
            }
            horiz[row + x] = sum / (x1 - x0 + 1) as f32;
        }
    }

    // Vertical pass with clamping borders.
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        let inv = 1.0 / (y1 - y0 + 1) as f32;
        for x in 0..w {
            let mut sum = 0.0f32;
            for ky in y0..=y1 {
                sum += horiz[ky * w + x];
            }
            out[y * w + x] = sum * inv;
        }
    }

    out
}

fn resolve_bg_rgb(grid: &WorkingGrid, bg_hex: &str) -> [f32; 3] {
    if let Ok([r, g, b, _]) = parse_hex_rgba(bg_hex) {
        return [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    }
    let (w, h) = (grid.w, grid.h);
    let (mut sr, mut sg, mut sb, mut count) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for y in 0..h {
        let on_y_border = y == 0 || y + 1 == h;
        for x in 0..w {
            if on_y_border || x == 0 || x + 1 == w {
                let idx = y * w + x;
                sr += grid.r[idx];
                sg += grid.g[idx];
                sb += grid.b[idx];
                count += 1.0;
            }
        }
    }
    if count > 0.0 {
        [sr / count, sg / count, sb / count]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn compute_saliency_and_structure(grid: &WorkingGrid, bg_rgb: [f32; 3]) -> SaliencyMaps {
    let w = grid.w;
    let h = grid.h;
    let n = w * h;

    let bg_lum = 0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2];
    let bg_rg = bg_rgb[0] - bg_rgb[1];
    // Matches WorkingGrid::from_rgba convention: by = b - 0.5 * (r + g).
    let bg_by = bg_rgb[2] - 0.5 * (bg_rgb[0] + bg_rgb[1]);

    let l1 = box_blur_separable(&grid.lum, w, h, 1);
    let l3 = box_blur_separable(&grid.lum, w, h, 3);
    let l7 = box_blur_separable(&grid.lum, w, h, 7);

    let rg1 = box_blur_separable(&grid.rg, w, h, 1);
    let rg3 = box_blur_separable(&grid.rg, w, h, 3);
    let rg7 = box_blur_separable(&grid.rg, w, h, 7);

    let by1 = box_blur_separable(&grid.by, w, h, 1);
    let by3 = box_blur_separable(&grid.by, w, h, 3);
    let by7 = box_blur_separable(&grid.by, w, h, 7);

    // Compute Sobel gradients on smoothed luminance (suppresses 1px/2px texture noise)
    // and raw fine-scale Laplacian magnitude for noise suppression.
    let mut grad_x = vec![0.0f32; n];
    let mut grad_y = vec![0.0f32; n];
    let mut jxx = vec![0.0f32; n];
    let mut jyy = vec![0.0f32; n];
    let mut jxy = vec![0.0f32; n];
    let mut mid_energy = vec![0.0f32; n];
    let mut luma_sal = vec![0.0f32; n];
    let mut chroma_sal = vec![0.0f32; n];
    let mut edge_sal = vec![0.0f32; n];
    let mut saliency = vec![0.0f32; n];

    let sample = |buf: &[f32], x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, (w - 1) as isize) as usize;
        let cy = y.clamp(0, (h - 1) as isize) as usize;
        buf[cy * w + cx]
    };

    for y in 0..h {
        let iy = y as isize;
        for x in 0..w {
            let ix = x as isize;
            let idx = y * w + x;

            // Sobel on smoothed luminance l1.
            let gx = -sample(&l1, ix - 1, iy - 1) + sample(&l1, ix + 1, iy - 1)
                - 2.0 * sample(&l1, ix - 1, iy)
                + 2.0 * sample(&l1, ix + 1, iy)
                - sample(&l1, ix - 1, iy + 1)
                + sample(&l1, ix + 1, iy + 1);
            let gy = -sample(&l1, ix - 1, iy - 1)
                - 2.0 * sample(&l1, ix, iy - 1)
                - sample(&l1, ix + 1, iy - 1)
                + sample(&l1, ix - 1, iy + 1)
                + 2.0 * sample(&l1, ix, iy + 1)
                + sample(&l1, ix + 1, iy + 1);

            let gx = gx * 0.25;
            let gy = gy * 0.25;
            grad_x[idx] = gx;
            grad_y[idx] = gy;
            jxx[idx] = gx * gx;
            jyy[idx] = gy * gy;
            jxy[idx] = gx * gy;

            let smoothed_mag = (gx * gx + gy * gy).sqrt();
            let fine_noise = (grid.lum[idx] - l1[idx]).abs();
            // Damp pure high-frequency texture noise while keeping mid-frequency structure.
            let damped = (smoothed_mag - 0.5 * fine_noise).max(0.0);
            mid_energy[idx] = damped;

            // Multi-scale center-surround saliency across luminance and opponent channels.
            let cs_l = ((l1[idx] - l3[idx]).abs()
                + (l1[idx] - l7[idx]).abs()
                + 0.5 * (l3[idx] - l7[idx]).abs())
                / 2.5;
            let cs_rg = ((rg1[idx] - rg3[idx]).abs() + (rg1[idx] - rg7[idx]).abs()) * 0.5;
            let cs_by = ((by1[idx] - by3[idx]).abs() + (by1[idx] - by7[idx]).abs()) * 0.5;

            // Suppress pixels dominated by high-frequency alternating noise.
            let noise_penalty = 1.0 / (1.0 + 6.0 * fine_noise);
            let global_l = (l1[idx] - bg_lum).abs();
            let global_c = ((rg1[idx] - bg_rg).powi(2) + (by1[idx] - bg_by).powi(2)).sqrt();
            let ls = (0.65 * global_l + 0.35 * cs_l) * noise_penalty;
            let cs = (1.35 * global_c + 0.45 * (cs_rg + cs_by) * 0.5) * noise_penalty;
            let es = 0.25 * damped;
            luma_sal[idx] = ls;
            chroma_sal[idx] = cs;
            edge_sal[idx] = es;
            saliency[idx] = ls + cs + es;
        }
    }

    // Smooth structure tensor components for stable orientation estimates.
    let sjxx = box_blur_separable(&jxx, w, h, 1);
    let sjyy = box_blur_separable(&jyy, w, h, 1);
    let sjxy = box_blur_separable(&jxy, w, h, 1);

    // Normalize saliency channels together and mid_energy into [0, 1].
    let max_sal = saliency.iter().copied().fold(0.0f32, f32::max);
    if max_sal > 1e-6 {
        let inv = 1.0 / max_sal;
        for i in 0..n {
            saliency[i] = (saliency[i] * inv).clamp(0.0, 1.0);
            luma_sal[i] = (luma_sal[i] * inv).clamp(0.0, 1.0);
            chroma_sal[i] = (chroma_sal[i] * inv).clamp(0.0, 1.0);
            edge_sal[i] = (edge_sal[i] * inv).clamp(0.0, 1.0);
        }
    }
    let max_energy = mid_energy.iter().copied().fold(0.0f32, f32::max);
    if max_energy > 1e-6 {
        for v in &mut mid_energy {
            *v = (*v / max_energy).clamp(0.0, 1.0);
        }
    }

    SaliencyMaps {
        sal: saliency,
        luma_sal,
        chroma_sal,
        edge_sal,
        energy: mid_energy,
        jxx: sjxx,
        jyy: sjyy,
        jxy: sjxy,
    }
}

fn orientation_from_tensor(sum_jxx: f32, sum_jyy: f32, sum_jxy: f32) -> &'static str {
    let trace = sum_jxx + sum_jyy;
    if trace <= 1e-7 {
        return "isotropic";
    }
    let diff = sum_jxx - sum_jyy;
    let disc = (diff * diff + 4.0 * sum_jxy * sum_jxy).sqrt();
    let coherence = disc / trace;
    if coherence < 0.25 {
        return "isotropic";
    }
    // Principal gradient direction theta; dominant edge orientation is perpendicular.
    let grad_angle = 0.5 * (2.0 * sum_jxy).atan2(diff);
    let edge_angle = grad_angle + std::f32::consts::FRAC_PI_2;
    let deg = edge_angle.to_degrees().rem_euclid(180.0);
    if deg < 22.5 || deg >= 157.5 {
        "horizontal"
    } else if (67.5..112.5).contains(&deg) {
        "vertical"
    } else if (22.5..67.5).contains(&deg) {
        "diagonal-pos"
    } else {
        "diagonal-neg"
    }
}

pub(crate) fn clipped_norm_bbox(layer: &LayerBox, canvas_w: f32, canvas_h: f32) -> Option<[f32; 4]> {
    if canvas_w <= 0.0 || canvas_h <= 0.0 || layer.w <= 0.0 || layer.h <= 0.0 {
        return None;
    }
    let x0 = (layer.x / canvas_w).clamp(0.0, 1.0);
    let y0 = (layer.y / canvas_h).clamp(0.0, 1.0);
    let x1 = ((layer.x + layer.w) / canvas_w).clamp(0.0, 1.0);
    let y1 = ((layer.y + layer.h) / canvas_h).clamp(0.0, 1.0);
    let nw = x1 - x0;
    let nh = y1 - y0;
    if nw <= 0.0 || nh <= 0.0 {
        return None;
    }
    Some([x0, y0, nw, nh])
}

pub(crate) fn grid_bounds(bbox: [f32; 4], gw: usize, gh: usize) -> (usize, usize, usize, usize) {
    let x0 = ((bbox[0] * gw as f32).floor() as usize).min(gw.saturating_sub(1));
    let y0 = ((bbox[1] * gh as f32).floor() as usize).min(gh.saturating_sub(1));
    let x1 = (((bbox[0] + bbox[2]) * gw as f32).ceil() as usize).clamp(x0 + 1, gw);
    let y1 = (((bbox[1] + bbox[3]) * gh as f32).ceil() as usize).clamp(y0 + 1, gh);
    (x0, y0, x1, y1)
}

pub(crate) fn pct_u8(v: f32) -> u8 {
    (v * 100.0).round().clamp(0.0, 100.0) as u8
}

fn zone_from_bbox(bbox: [f32; 4]) -> &'static str {
    let cx = bbox[0] + bbox[2] * 0.5;
    let cy = bbox[1] + bbox[3] * 0.5;
    let col = if cx < 1.0 / 3.0 {
        0
    } else if cx < 2.0 / 3.0 {
        1
    } else {
        2
    };
    let row = if cy < 1.0 / 3.0 {
        0
    } else if cy < 2.0 / 3.0 {
        1
    } else {
        2
    };
    const ZONES: [&str; 9] = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"];
    ZONES[row * 3 + col]
}

fn region_stats(
    bbox: [f32; 4],
    gw: usize,
    gh: usize,
    maps: &SaliencyMaps,
) -> (f32, f32, f32, f32, &'static str, &'static str) {
    let (x0, y0, x1, y1) = grid_bounds(bbox, gw, gh);
    let mut sum_sal = 0.0f32;
    let mut sum_sal_sq = 0.0f32;
    let mut sum_l = 0.0f32;
    let mut sum_c = 0.0f32;
    let mut sum_k = 0.0f32;
    let mut max_sal = 0.0f32;
    let mut sum_energy = 0.0f32;
    let mut s_jxx = 0.0f32;
    let mut s_jyy = 0.0f32;
    let mut s_jxy = 0.0f32;
    let mut count = 0.0f32;

    for y in y0..y1 {
        let row = y * gw;
        for x in x0..x1 {
            let i = row + x;
            let s = maps.sal[i];
            sum_sal += s;
            sum_sal_sq += s * s;
            sum_l += maps.luma_sal[i];
            sum_c += maps.chroma_sal[i];
            sum_k += maps.edge_sal[i];
            if s > max_sal {
                max_sal = s;
            }
            sum_energy += maps.energy[i];
            s_jxx += maps.jxx[i];
            s_jyy += maps.jyy[i];
            s_jxy += maps.jxy[i];
            count += 1.0;
        }
    }

    if count <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0, "isotropic", "L");
    }
    let mean_sal = sum_sal / count;
    let variance = (sum_sal_sq / count - mean_sal * mean_sal).max(0.0);
    let density = (sum_energy / count).clamp(0.0, 1.0);
    let orientation = orientation_from_tensor(s_jxx, s_jyy, s_jxy);
    let driver = if sum_c > sum_l && sum_c > sum_k {
        "C"
    } else if sum_k > sum_l && sum_k >= sum_c {
        "K"
    } else {
        "L"
    };
    (mean_sal, max_sal, variance, density, orientation, driver)
}

fn color_matches_hex(a: &str, b: &str) -> bool {
    match (parse_hex_rgba(a), parse_hex_rgba(b)) {
        (Ok(ca), Ok(cb)) => {
            ca[0].abs_diff(cb[0]) <= 2
                && ca[1].abs_diff(cb[1]) <= 2
                && ca[2].abs_diff(cb[2]) <= 2
                && ca[3].abs_diff(cb[3]) <= 2
        }
        _ => a.trim().eq_ignore_ascii_case(b.trim()),
    }
}

pub(crate) fn is_full_canvas_background_layer(
    layer: &LayerBox,
    canvas_w: f32,
    canvas_h: f32,
    bg_hex: &str,
    sal_variance: f32,
) -> bool {
    let canvas_area = (canvas_w * canvas_h).max(1.0);
    let area = (layer.w * layer.h).max(0.0);
    if area < 0.92 * canvas_area {
        return false;
    }
    if layer.is_media {
        return false;
    }
    if let Some(fill) = &layer.fill
        && color_matches_hex(fill, bg_hex)
    {
        return true;
    }
    sal_variance < 0.002
}

fn pad_bbox(b: [f32; 4], pad: f32) -> [f32; 4] {
    let x0 = (b[0] - pad).clamp(0.0, 1.0);
    let y0 = (b[1] - pad).clamp(0.0, 1.0);
    let x1 = (b[0] + b[2] + pad).clamp(0.0, 1.0);
    let y1 = (b[1] + b[3] + pad).clamp(0.0, 1.0);
    [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]
}

#[inline]
fn region_weight(mean_sal: f32, max_sal: f32, area_norm: f32) -> f32 {
    (mean_sal * (0.25 + 0.75 * area_norm.powf(0.45)) + 0.10 * max_sal * area_norm.powf(0.25))
        .max(0.0)
}

fn cell_fg_fraction(
    grid: &WorkingGrid,
    cx: usize,
    cy: usize,
    cx1: usize,
    cy1: usize,
    bg_rgb: [f32; 3],
    thresh: f32,
) -> f32 {
    let mut fg = 0usize;
    let mut total = 0usize;
    for y in cy..cy1 {
        let row = y * grid.w;
        for x in cx..cx1 {
            let idx = row + x;
            let diff = (grid.r[idx] - bg_rgb[0])
                .abs()
                .max((grid.g[idx] - bg_rgb[1]).abs())
                .max((grid.b[idx] - bg_rgb[2]).abs());
            if diff > thresh {
                fg += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        fg as f32 / total as f32
    }
}

fn bboxes_overlap(a: [f32; 4], b: [f32; 4]) -> bool {
    let ax1 = a[0] + a[2];
    let ay1 = a[1] + a[3];
    let bx1 = b[0] + b[2];
    let by1 = b[1] + b[3];
    a[0] < bx1 && ax1 > b[0] && a[1] < by1 && ay1 > b[1]
}

pub(crate) fn build_scanpath_and_transitions(
    regions: &[RegionObservation],
) -> (Vec<String>, Vec<ScanpathTransition>) {
    if regions.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut remaining: Vec<usize> = (0..regions.len()).collect();
    // Start at highest weight region (tie-break by id ascending).
    remaining.sort_by(|&a, &b| {
        regions[b]
            .weight
            .partial_cmp(&regions[a].weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| regions[a].id.cmp(&regions[b].id))
    });

    let limit = regions.len().min(MAX_SCANPATH_LEN);
    let mut order: Vec<usize> = Vec::with_capacity(limit);
    let first = remaining.remove(0);
    order.push(first);

    while order.len() < limit && !remaining.is_empty() {
        let cur = &regions[*order.last().expect("non-empty")];
        let cx = cur.bbox[0] + cur.bbox[2] * 0.5;
        let cy = cur.bbox[1] + cur.bbox[3] * 0.5;

        let mut best_pos = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (pos, &idx) in remaining.iter().enumerate() {
            let r = &regions[idx];
            let rx = r.bbox[0] + r.bbox[2] * 0.5;
            let ry = r.bbox[1] + r.bbox[3] * 0.5;
            let dist = ((rx - cx) * (rx - cx) + (ry - cy) * (ry - cy)).sqrt();
            let score = r.weight / (1.0 + 0.8 * dist);
            let better = score > best_score + 1e-7
                || ((score - best_score).abs() <= 1e-7 && r.id < regions[remaining[best_pos]].id);
            if better {
                best_score = score;
                best_pos = pos;
            }
        }
        order.push(remaining.remove(best_pos));
    }

    let scanpath: Vec<String> = order.iter().map(|&i| regions[i].id.clone()).collect();
    let mut transitions = Vec::new();
    for step in 0..order.len().saturating_sub(1) {
        let from_idx = order[step];
        let to_idx = order[step + 1];
        if step + 2 < order.len() {
            let alt_idx = order[step + 2];
            let w_primary = regions[to_idx].weight.max(0.001);
            let w_alt = regions[alt_idx].weight.max(0.001);
            let denom = w_primary + 0.35 * w_alt;
            let p_primary = round4((w_primary / denom).clamp(0.0, 1.0));
            let p_alt = round4((1.0 - p_primary).max(0.0));
            transitions.push(ScanpathTransition {
                from: regions[from_idx].id.clone(),
                to: regions[to_idx].id.clone(),
                prob: p_primary,
            });
            if p_alt > 0.0 {
                transitions.push(ScanpathTransition {
                    from: regions[from_idx].id.clone(),
                    to: regions[alt_idx].id.clone(),
                    prob: p_alt,
                });
            }
        } else {
            transitions.push(ScanpathTransition {
                from: regions[from_idx].id.clone(),
                to: regions[to_idx].id.clone(),
                prob: 1.0,
            });
        }
    }

    (scanpath, transitions)
}

/// Compare predicted scanpath order against a [`MountainExpectation`].
pub fn compute_mountain_alignment(
    scanpath: &[String],
    mountain: &MountainExpectation,
) -> MountainAlignment {
    let expected_ids: Vec<&str> = mountain
        .expected_path
        .iter()
        .map(|s| s.subject_id.as_str())
        .collect();
    let expected_first = expected_ids.first().map(|s| (*s).to_string());
    let predicted_first = scanpath.first().cloned();
    let first_fixation_match = match (&expected_first, &predicted_first) {
        (Some(e), Some(p)) => e == p,
        _ => false,
    };

    let predicted_rank: HashMap<&str, usize> = scanpath
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    // Pairwise concordance score in [-1.0, 1.0].
    let mut concordant = 0i32;
    let mut discordant = 0i32;
    for i in 0..expected_ids.len() {
        for j in (i + 1)..expected_ids.len() {
            match (
                predicted_rank.get(expected_ids[i]),
                predicted_rank.get(expected_ids[j]),
            ) {
                (Some(&ra), Some(&rb)) => {
                    if ra < rb {
                        concordant += 1;
                    } else if ra > rb {
                        discordant += 1;
                    }
                }
                (Some(_), None) => concordant += 1,
                (None, Some(_)) => discordant += 1,
                (None, None) => {}
            }
        }
    }
    let total_pairs = concordant + discordant;
    let order_correlation = if total_pairs > 0 {
        round4((concordant - discordant) as f32 / total_pairs as f32)
    } else if first_fixation_match {
        1.0
    } else {
        0.0
    };

    // Find region with the largest rank drift.
    let penalty_rank = scanpath.len() + expected_ids.len();
    let mut max_drift_region: Option<String> = None;
    let mut max_drift = 0usize;
    for (exp_idx, exp_id) in expected_ids.iter().enumerate() {
        let pred_idx = predicted_rank.get(*exp_id).copied().unwrap_or(penalty_rank);
        let drift = pred_idx.abs_diff(exp_idx);
        if drift > max_drift {
            max_drift = drift;
            max_drift_region = Some((*exp_id).to_string());
        }
    }
    if max_drift == 0 {
        max_drift_region = None;
    }

    let summary = if expected_ids.is_empty() {
        "empty mountain expectation".to_string()
    } else if first_fixation_match && order_correlation >= 0.99 {
        "scanpath matches expected mountain order".to_string()
    } else {
        format!(
            "first_fixation_match={first_fixation_match} correlation={order_correlation:.4}{}",
            max_drift_region
                .as_deref()
                .map(|r| format!(" max_drift={r}"))
                .unwrap_or_default()
        )
    };

    MountainAlignment {
        first_fixation_match,
        expected_first,
        predicted_first,
        order_correlation,
        max_drift_region,
        summary,
    }
}

pub(crate) fn compute_color_feeling(
    grid: &WorkingGrid,
    bg_hex: &str,
    regions: &[RegionObservation],
) -> ColorFeeling {
    let [bgr, bgg, bgb, _] = parse_hex_rgba(bg_hex).unwrap_or([0, 0, 0, 255]);
    let (bg_r, bg_g, bg_b) = (bgr as f32 / 255.0, bgg as f32 / 255.0, bgb as f32 / 255.0);

    let mut sum_warm = 0.0f32;
    let mut sum_sat = 0.0f32;
    let mut non_bg = 0usize;
    let mut buckets: HashMap<(u8, u8, u8), usize> = HashMap::new();

    for i in 0..(grid.w * grid.h) {
        let (r, g, b) = (grid.r[i], grid.g[i], grid.b[i]);
        let dist = (r - bg_r).abs() + (g - bg_g).abs() + (b - bg_b).abs();
        if dist <= 0.08 {
            continue;
        }
        non_bg += 1;
        sum_warm += r - b;
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        if max_c > 1e-5 {
            sum_sat += (max_c - min_c) / max_c;
        }
        let qr = (r * 15.0).round().clamp(0.0, 15.0) as u8;
        let qg = (g * 15.0).round().clamp(0.0, 15.0) as u8;
        let qb = (b * 15.0).round().clamp(0.0, 15.0) as u8;
        *buckets.entry((qr, qg, qb)).or_insert(0) += 1;
    }

    let (temp, sat_pct, dominant) = if non_bg == 0 {
        ("neutral".to_string(), 0, Vec::new())
    } else {
        let mean_warm = sum_warm / non_bg as f32;
        let temp = if mean_warm > 0.06 {
            "warm"
        } else if mean_warm < -0.06 {
            "cool"
        } else {
            "neutral"
        };
        let sat_pct = pct_u8(sum_sat / non_bg as f32);
        let mut entries: Vec<(String, usize)> = buckets
            .into_iter()
            .map(|((qr, qg, qb), count)| {
                (format!("#{:02X}{:02X}{:02X}", qr * 17, qg * 17, qb * 17), count)
            })
            .collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let dominant = entries
            .into_iter()
            .take(3)
            .map(|(hex, count)| (hex, pct_u8(count as f32 / non_bg as f32)))
            .collect();
        (temp.to_string(), sat_pct, dominant)
    };

    let mut pop: Vec<(&str, u8)> = regions
        .iter()
        .filter(|r| r.driver == "C" && r.weight_pct >= 10)
        .map(|r| (r.id.as_str(), r.weight_pct))
        .collect();
    pop.sort_by(|a, b| a.0.cmp(b.0));

    let mut clash_pairs: Vec<[String; 2]> = Vec::new();
    for i in 0..pop.len() {
        for j in (i + 1)..pop.len() {
            if pop[i].1.abs_diff(pop[j].1) <= 8 {
                clash_pairs.push([pop[i].0.to_string(), pop[j].0.to_string()]);
                if clash_pairs.len() >= 3 {
                    break;
                }
            }
        }
        if clash_pairs.len() >= 3 {
            break;
        }
    }
    let pop_regions = pop.into_iter().map(|(id, _)| id.to_string()).collect();

    ColorFeeling {
        temp,
        sat_pct,
        dominant,
        pop_regions,
        clash_pairs,
    }
}

pub(crate) fn compute_hierarchy_feeling(
    regions: &[RegionObservation],
    scanpath: &[String],
) -> HierarchyFeeling {
    if scanpath.is_empty() {
        return HierarchyFeeling::default();
    }
    let by_id: HashMap<&str, &RegionObservation> =
        regions.iter().map(|r| (r.id.as_str(), r)).collect();
    let ordered: Vec<&RegionObservation> = scanpath
        .iter()
        .filter_map(|id| by_id.get(id.as_str()).copied())
        .collect();
    let max_w = ordered.iter().map(|r| r.weight).fold(0.0f32, f32::max);
    if ordered.is_empty() || max_w <= 1e-6 {
        return HierarchyFeeling::default();
    }

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    let mut supporting = Vec::new();
    for r in &ordered {
        if r.weight >= 0.7 * max_w {
            primary.push(r.id.clone());
        } else if r.weight >= 0.35 * max_w {
            secondary.push(r.id.clone());
        } else {
            supporting.push(r.id.clone());
        }
    }
    let tiers: Vec<Vec<String>> = [primary, secondary, supporting]
        .into_iter()
        .filter(|t| !t.is_empty())
        .collect();

    let separation_pct = if ordered.len() <= 1 {
        100
    } else {
        let mut weights: Vec<f32> = ordered.iter().map(|r| r.weight).collect();
        weights.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let w0 = weights[0].max(1e-6);
        let w_next = weights
            .iter()
            .copied()
            .find(|&w| w < 0.7 * max_w)
            .unwrap_or(weights[1]);
        pct_u8((w0 - w_next) / w0)
    };

    let mut flat_pairs = Vec::new();
    for pair in ordered.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.weight_pct >= 15 && b.weight_pct >= 15 && a.weight_pct.abs_diff(b.weight_pct) <= 3 {
            flat_pairs.push([a.id.clone(), b.id.clone()]);
            if flat_pairs.len() >= 3 {
                break;
            }
        }
    }

    HierarchyFeeling {
        tiers,
        separation_pct,
        flat_pairs,
    }
}

pub(crate) fn crowded_regions_from_regions(regions: &[RegionObservation]) -> Vec<String> {
    let mut crowded_regions: Vec<String> = regions
        .iter()
        .filter(|r| r.density >= 0.45)
        .map(|r| r.id.clone())
        .collect();
    crowded_regions.sort();
    crowded_regions
}

pub(crate) fn quiet_zones_from_map(sal: &[f32], gw: usize, gh: usize) -> Vec<String> {
    const ZONES: [&str; 9] = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"];
    let mut zone_sums = [0.0f32; 9];
    let mut zone_counts = [0usize; 9];
    for y in 0..gh {
        let row = (y * 3 / gh.max(1)).min(2);
        for x in 0..gw {
            let col = (x * 3 / gw.max(1)).min(2);
            let zi = row * 3 + col;
            zone_sums[zi] += sal[y * gw + x];
            zone_counts[zi] += 1;
        }
    }
    let mut zone_energy: Vec<(usize, f32)> = (0..9)
        .map(|i| {
            let mean = if zone_counts[i] > 0 {
                zone_sums[i] / zone_counts[i] as f32
            } else {
                0.0
            };
            (i, mean)
        })
        .collect();
    zone_energy.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    zone_energy
        .into_iter()
        .take(3)
        .map(|(i, _)| ZONES[i].to_string())
        .collect()
}

fn compute_density_metrics(
    grid: &WorkingGrid,
    maps: &SaliencyMaps,
    regions: &[RegionObservation],
) -> (u8, u8, Vec<String>, Vec<String>) {
    let n = (grid.w * grid.h).max(1) as f32;
    let sum_energy: f32 = maps.energy.iter().sum();
    let high_energy = maps.energy.iter().filter(|&&e| e >= 0.35).count() as f32;
    let info_density_pct = pct_u8(sum_energy / n);
    let clutter_pct = pct_u8(high_energy / n);
    let crowded_regions = crowded_regions_from_regions(regions);
    let quiet_zones = quiet_zones_from_map(&maps.sal, grid.w, grid.h);

    (info_density_pct, clutter_pct, crowded_regions, quiet_zones)
}

pub(crate) fn make_region(
    id: String,
    kind: &str,
    bbox: [f32; 4],
    raw_weight: f32,
    density: f32,
    orientation: &str,
    driver: &str,
) -> RegionObservation {
    let bbox = [
        round4(bbox[0]),
        round4(bbox[1]),
        round4(bbox[2]),
        round4(bbox[3]),
    ];
    RegionObservation {
        id,
        kind: kind.to_string(),
        bbox,
        weight: raw_weight,
        weight_pct: 0,
        driver: driver.to_string(),
        zone: zone_from_bbox(bbox).to_string(),
        density: round4(density),
        orientation: orientation.to_string(),
    }
}

impl PerceptionPort for ClassicalPerceptionBackend {
    fn backend(&self) -> &'static str {
        "classical-v0"
    }

    fn observe(&self, input: &PerceptionInput<'_>) -> Result<PerceptionSnapshot> {
        let grid = WorkingGrid::from_rgba(input.rgba, input.width, input.height)?;
        let bg_hex = input.canvas.background.as_str();
        let bg_rgb = resolve_bg_rgb(&grid, bg_hex);
        let maps = compute_saliency_and_structure(&grid, bg_rgb);

        let canvas_w = input.canvas.width as f32;
        let canvas_h = input.canvas.height as f32;

        let total_layers = input.layers.len();
        let mut regions: Vec<RegionObservation> = Vec::new();
        let mut covered_bboxes: Vec<[f32; 4]> = Vec::new();

        for (idx, layer) in input.layers.iter().enumerate() {
            let Some(bbox) = clipped_norm_bbox(layer, canvas_w, canvas_h) else {
                continue;
            };
            let (mean_sal, max_sal, variance, density, orientation, driver) =
                region_stats(bbox, grid.w, grid.h, &maps);

            if total_layers > 1
                && is_full_canvas_background_layer(layer, canvas_w, canvas_h, bg_hex, variance)
            {
                continue;
            }

            let id = if layer.id.trim().is_empty() {
                format!("layer-{idx}")
            } else {
                layer.id.clone()
            };
            let area_norm = (bbox[2] * bbox[3]).clamp(0.0, 1.0);
            let raw_weight = region_weight(mean_sal, max_sal, area_norm);

            let is_full_canvas_media =
                layer.is_media && (layer.w * layer.h) >= 0.92 * (canvas_w * canvas_h).max(1.0);
            if is_full_canvas_media {
                continue;
            }
            covered_bboxes.push(bbox);

            regions.push(make_region(
                id,
                &layer.kind,
                bbox,
                raw_weight,
                density,
                orientation,
                driver,
            ));
        }

        // Unattributed hotspot fallback: scan 16x16 grid cells outside covered layer bboxes.
        let mut cell_candidates: Vec<(f32, [f32; 4], f32, &'static str, &'static str)> = Vec::new();
        let mut cy = 0usize;
        while cy < grid.h {
            let cy1 = (cy + HOTSPOT_CELL).min(grid.h);
            let mut cx = 0usize;
            while cx < grid.w {
                let cx1 = (cx + HOTSPOT_CELL).min(grid.w);
                let bbox = [
                    cx as f32 / grid.w as f32,
                    cy as f32 / grid.h as f32,
                    (cx1 - cx) as f32 / grid.w as f32,
                    (cy1 - cy) as f32 / grid.h as f32,
                ];
                if !covered_bboxes
                    .iter()
                    .any(|b| bboxes_overlap(pad_bbox(*b, 0.04), bbox))
                    && cell_fg_fraction(&grid, cx, cy, cx1, cy1, bg_rgb, 0.08) >= 0.15
                {
                    let (mean_sal, max_sal, _var, density, orientation, driver) =
                        region_stats(bbox, grid.w, grid.h, &maps);
                    let peak = 0.5 * mean_sal + 0.5 * max_sal;
                    if max_sal >= 0.65 && peak >= 0.35 {
                        let area_norm = (bbox[2] * bbox[3]).clamp(0.0, 1.0);
                        let raw_weight = region_weight(mean_sal, max_sal, area_norm);
                        cell_candidates.push((raw_weight, bbox, density, orientation, driver));
                    }
                }
                cx += HOTSPOT_CELL;
            }
            cy += HOTSPOT_CELL;
        }
        cell_candidates.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1[1].partial_cmp(&b.1[1]).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.1[0].partial_cmp(&b.1[0]).unwrap_or(std::cmp::Ordering::Equal))
        });
        for (i, (raw_weight, bbox, density, orientation, driver)) in
            cell_candidates.into_iter().take(MAX_HOTSPOTS).enumerate()
        {
            regions.push(make_region(
                format!("hotspot-{}", i + 1),
                "hotspot",
                bbox,
                raw_weight,
                density,
                orientation,
                driver,
            ));
        }

        // Normalize weights to sum to 1.0 (if total > 0) and round to 4 decimals.
        let total_weight: f32 = regions.iter().map(|r| r.weight).sum();
        if total_weight > 1e-6 {
            for r in &mut regions {
                r.weight = round4(r.weight / total_weight);
                r.weight_pct = pct_u8(r.weight);
            }
        } else {
            for r in &mut regions {
                r.weight = 0.0;
                r.weight_pct = 0;
            }
        }

        // Canonical ordering: always sort regions by id ascending.
        regions.sort_by(|a, b| a.id.cmp(&b.id));

        let (scanpath, transitions) = build_scanpath_and_transitions(&regions);
        let alignment = input
            .mountain
            .map(|m| compute_mountain_alignment(&scanpath, m));
        let (info_density_pct, clutter_pct, crowded_regions, quiet_zones) =
            compute_density_metrics(&grid, &maps, &regions);
        let color_feel = compute_color_feeling(&grid, bg_hex, &regions);
        let hierarchy_feel = compute_hierarchy_feeling(&regions, &scanpath);

        Ok(PerceptionSnapshot {
            schema_version: PERCEPTION_SCHEMA_VERSION,
            backend: self.backend().to_string(),
            doc_revision: input.doc_revision,
            obs_version: 0,
            width: input.width,
            height: input.height,
            regions,
            scanpath,
            transitions,
            alignment,
            info_density_pct,
            clutter_pct,
            crowded_regions,
            quiet_zones,
            color_feel,
            hierarchy_feel,
            horizons: None,
            motion_feel: None,
        })
    }
}

/// Threshold policy for L0-L3 observation gating.
#[derive(Debug, Clone)]
pub struct ObservationPolicy {
    pub weight_epsilon: f32,
    pub snapshot_interval: u32,
    pub topology_change_ratio: f32,
}

impl Default for ObservationPolicy {
    fn default() -> Self {
        Self {
            weight_epsilon: 0.015,
            snapshot_interval: 5,
            topology_change_ratio: 0.5,
        }
    }
}

/// Deterministic FNV-1a hash over a serialized [`MountainExpectation`].
pub fn mountain_hash(mountain: Option<&MountainExpectation>) -> u64 {
    let Some(m) = mountain else {
        return 0;
    };
    let bytes = serde_json::to_vec(m).unwrap_or_default();
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Authoritative L0-L3 observation history and delta gate.
#[derive(Debug, Clone, Default)]
pub struct ObservationStore {
    next_version: u64,
    snapshots: VecDeque<PerceptionSnapshot>,
    last_snapshot_version: Option<u64>,
    deltas_since_snapshot: u32,
    last_cache_key: Option<(u64, u64)>,
    policy: ObservationPolicy,
}

fn compute_delta(
    prev: &PerceptionSnapshot,
    curr: &PerceptionSnapshot,
    epsilon: f32,
) -> PerceptionDelta {
    let prev_map: BTreeMap<&str, f32> = prev
        .regions
        .iter()
        .map(|r| (r.id.as_str(), r.weight))
        .collect();
    let curr_map: BTreeMap<&str, f32> = curr
        .regions
        .iter()
        .map(|r| (r.id.as_str(), r.weight))
        .collect();

    let mut delta = BTreeMap::new();
    let mut added = Vec::new();
    let mut removed = Vec::new();

    for (id, &cw) in &curr_map {
        match prev_map.get(id) {
            Some(&pw) => {
                let d = round4(cw - pw);
                if d.abs() >= epsilon {
                    delta.insert((*id).to_string(), d);
                }
            }
            None => added.push((*id).to_string()),
        }
    }
    for id in prev_map.keys() {
        if !curr_map.contains_key(id) {
            removed.push((*id).to_string());
        }
    }

    let scanpath_changed = prev.scanpath != curr.scanpath;
    let alignment_changed = prev.alignment != curr.alignment;

    PerceptionDelta {
        base: prev.obs_version,
        version: curr.obs_version,
        doc_revision: curr.doc_revision,
        delta,
        added,
        removed,
        scanpath_changed,
        scanpath: scanpath_changed.then(|| curr.scanpath.clone()),
        alignment: if alignment_changed {
            curr.alignment.clone()
        } else {
            None
        },
    }
}

fn pick_roi_hint(snapshot: &PerceptionSnapshot) -> Option<[f32; 4]> {
    if let Some(target_id) = snapshot
        .alignment
        .as_ref()
        .and_then(|a| a.max_drift_region.as_deref())
        && let Some(region) = snapshot.regions.iter().find(|r| r.id == target_id)
    {
        return Some(region.bbox);
    }
    snapshot
        .regions
        .iter()
        .max_by(|a, b| {
            a.weight
                .partial_cmp(&b.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.id.cmp(&a.id))
        })
        .map(|r| r.bbox)
}

impl ObservationStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_and_decide(
        &mut self,
        mut snapshot: PerceptionSnapshot,
        mode: &str,
        critical_qa_count: usize,
    ) -> Result<ObservationDecision> {
        let mode_norm = mode.trim().to_ascii_lowercase();
        if !matches!(mode_norm.as_str(), "auto" | "l1" | "l2" | "l3") {
            return Err(PerceptionError(format!(
                "unknown observation mode \"{mode}\"; expected auto|l1|l2|l3"
            )));
        }

        self.next_version = self.next_version.saturating_add(1);
        snapshot.obs_version = self.next_version;
        snapshot.regions.sort_by(|a, b| a.id.cmp(&b.id));

        let prev = self.snapshots.back().cloned();
        let computed_delta = prev
            .as_ref()
            .map(|p| compute_delta(p, &snapshot, self.policy.weight_epsilon));

        let inverted_mountain = snapshot
            .alignment
            .as_ref()
            .is_some_and(|a| !a.first_fixation_match && a.order_correlation < 0.0);
        let prev_len = prev.as_ref().map_or(0, |p| p.regions.len());
        let churn = computed_delta
            .as_ref()
            .map_or(0, |d| d.added.len() + d.removed.len());
        let drastic_churn = prev_len > 0
            && churn > ((prev_len as f32) * self.policy.topology_change_ratio) as usize;
        let alignment_changed = match (&prev, &snapshot.alignment) {
            (Some(p), curr) => &p.alignment != curr,
            (None, _) => false,
        };

        let decision = if mode_norm == "l3"
            || (mode_norm == "auto" && (critical_qa_count > 0 || inverted_mountain))
        {
            let roi_hint = pick_roi_hint(&snapshot);
            let reason = if mode_norm == "l3" {
                "explicit L3 escalation requested".to_string()
            } else if critical_qa_count > 0 {
                format!("{critical_qa_count} critical QA issue(s) detected")
            } else {
                "mountain alignment inverted (first fixation mismatch and negative correlation)"
                    .to_string()
            };
            let base_version = prev.as_ref().map(|p| p.obs_version);
            let (delta, snapshot_out) = if prev.is_none() {
                self.deltas_since_snapshot = 0;
                self.last_snapshot_version = Some(snapshot.obs_version);
                (None, Some(snapshot.clone()))
            } else {
                (computed_delta, None)
            };
            ObservationDecision {
                level: "L3".to_string(),
                wake_agent: true,
                reason,
                base_version,
                version: snapshot.obs_version,
                doc_revision: snapshot.doc_revision,
                delta,
                snapshot: snapshot_out,
                roi_hint,
            }
        } else if prev.is_none()
            || mode_norm == "l2"
            || self.deltas_since_snapshot >= self.policy.snapshot_interval
            || drastic_churn
        {
            let reason = if prev.is_none() {
                "initial baseline observation".to_string()
            } else if mode_norm == "l2" {
                "explicit L2 full snapshot requested".to_string()
            } else if drastic_churn {
                format!("drastic region topology churn ({churn} added/removed)")
            } else {
                format!(
                    "snapshot interval reached ({} deltas)",
                    self.deltas_since_snapshot
                )
            };
            let base_version = prev.as_ref().map(|p| p.obs_version);
            self.deltas_since_snapshot = 0;
            self.last_snapshot_version = Some(snapshot.obs_version);
            ObservationDecision {
                level: "L2".to_string(),
                wake_agent: true,
                reason,
                base_version,
                version: snapshot.obs_version,
                doc_revision: snapshot.doc_revision,
                delta: None,
                snapshot: Some(snapshot.clone()),
                roi_hint: None,
            }
        } else if mode_norm == "auto"
            && computed_delta.as_ref().is_some_and(|d| {
                d.delta.is_empty()
                    && d.added.is_empty()
                    && d.removed.is_empty()
                    && !d.scanpath_changed
            })
            && !alignment_changed
        {
            let base_version = prev.as_ref().map(|p| p.obs_version);
            ObservationDecision {
                level: "L0".to_string(),
                wake_agent: false,
                reason: "no perceptual delta above epsilon".to_string(),
                base_version,
                version: snapshot.obs_version,
                doc_revision: snapshot.doc_revision,
                delta: None,
                snapshot: None,
                roi_hint: None,
            }
        } else {
            let base_version = prev.as_ref().map(|p| p.obs_version);
            self.deltas_since_snapshot = self.deltas_since_snapshot.saturating_add(1);
            ObservationDecision {
                level: "L1".to_string(),
                wake_agent: true,
                reason: if mode_norm == "l1" {
                    "explicit L1 delta requested".to_string()
                } else {
                    "incremental perceptual delta".to_string()
                },
                base_version,
                version: snapshot.obs_version,
                doc_revision: snapshot.doc_revision,
                delta: computed_delta,
                snapshot: None,
                roi_hint: None,
            }
        };

        self.snapshots.push_back(snapshot);
        while self.snapshots.len() > MAX_SNAPSHOT_HISTORY {
            self.snapshots.pop_front();
        }

        Ok(decision)
    }

    pub fn snapshot_by_version_or_revision(&self, key: u64) -> Option<&PerceptionSnapshot> {
        if let Some(snap) = self.snapshots.iter().find(|s| s.obs_version == key) {
            return Some(snap);
        }
        self.snapshots
            .iter()
            .rev()
            .find(|s| s.doc_revision == key)
    }

    pub fn latest(&self) -> Option<&PerceptionSnapshot> {
        self.snapshots.back()
    }

    pub fn diff(&self, from: u64, to: u64) -> Result<PerceptionDelta> {
        let a = self.snapshot_by_version_or_revision(from).ok_or_else(|| {
            PerceptionError(format!("perception snapshot not found for key {from}"))
        })?;
        let b = self.snapshot_by_version_or_revision(to).ok_or_else(|| {
            PerceptionError(format!("perception snapshot not found for key {to}"))
        })?;
        Ok(compute_delta(a, b, self.policy.weight_epsilon))
    }

    pub fn cached_for(&self, doc_revision: u64, mountain_hash: u64) -> Option<&PerceptionSnapshot> {
        if self.last_cache_key == Some((doc_revision, mountain_hash)) {
            self.snapshots.back()
        } else {
            None
        }
    }

    pub fn set_cache_key(&mut self, doc_revision: u64, mountain_hash: u64) {
        self.last_cache_key = Some((doc_revision, mountain_hash));
    }

    pub fn clear(&mut self) {
        self.next_version = 0;
        self.snapshots.clear();
        self.last_snapshot_version = None;
        self.deltas_since_snapshot = 0;
        self.last_cache_key = None;
    }
}

fn push_unique(out: &mut Vec<String>, flag: String) {
    if !out.iter().any(|existing| existing == &flag) {
        out.push(flag);
    }
}

/// Convert a deterministic QA JSON report into compact JIANGTUN enum flags.
pub fn extract_qa_flags(qa: &Value) -> Vec<String> {
    let mut flags = Vec::new();
    if let Some(errors) = qa.get("errors").and_then(Value::as_array) {
        for err in errors {
            if err.get("code").and_then(Value::as_str) == Some("missing_asset") {
                push_unique(&mut flags, "!ASSET".to_string());
            }
        }
    }
    if let Some(warnings) = qa.get("warnings").and_then(Value::as_array) {
        for w in warnings {
            let code = w.get("code").and_then(Value::as_str).unwrap_or("");
            let severity = w.get("severity").and_then(Value::as_str).unwrap_or("");
            let layer = w.get("layerId").and_then(Value::as_str).unwrap_or("unknown");
            let flag = match code {
                "text_clipped" => Some(format!("!CLIP:{layer}")),
                "out_of_canvas" if severity == "high" => Some(format!("!CLIP:{layer}")),
                "occluded_layer" => Some(format!("!OCC:{layer}")),
                "low_contrast_text" => Some(format!("!LOWC:{layer}")),
                "tiny_text" => Some(format!("!TINY:{layer}")),
                "empty_layer_geometry" => Some(format!("!EMPTY:{layer}")),
                _ => None,
            };
            if let Some(f) = flag {
                push_unique(&mut flags, f);
            }
        }
    }
    flags
}

/// Derive compact perception alert flags from a [`PerceptionSnapshot`].
pub fn extract_perception_flags(snapshot: &PerceptionSnapshot) -> Vec<String> {
    let mut flags = Vec::new();
    if let Some(a) = &snapshot.alignment
        && !a.first_fixation_match
        && let (Some(p), Some(e)) = (&a.predicted_first, &a.expected_first)
        && p != e
    {
        push_unique(&mut flags, format!("!HIJ:{p}>{e}"));
    }
    if let Some(a) = &snapshot.alignment
        && a.first_fixation_match
        && let Some(e) = &a.expected_first
        && let Some(h) = &snapshot.horizons
        && let Some((p1, pct)) = h.h1s.first()
        && p1 != e
        && *pct >= 15
    {
        push_unique(&mut flags, format!("!1S_MISS:{p1}>{e}"));
    }
    if snapshot.clutter_pct >= 35 {
        for id in snapshot.crowded_regions.iter().take(2) {
            push_unique(&mut flags, format!("!CLUT:{id}"));
        }
    }
    if let Some(m) = &snapshot.motion_feel {
        if m.whiplash_pct >= 45 {
            push_unique(&mut flags, "!WHIPLASH".to_string());
        }
        for id in m.unread_regions.iter().take(2) {
            push_unique(&mut flags, format!("!UNREAD:{id}"));
        }
        if m.dead_zone {
            push_unique(&mut flags, "!DEAD_ZONE".to_string());
        }
    }
    flags
}

/// Parse requested observation aspects (defaults to `["gaze"]`).
pub fn parse_aspects(raw: Option<&Value>) -> Result<Vec<String>> {
    const VALID: [&str; 7] = [
        "gaze",
        "color",
        "hierarchy",
        "density",
        "qa",
        "motion",
        "horizons",
    ];
    let Some(val) = raw else {
        return Ok(vec!["gaze".to_string()]);
    };
    if val.is_null() {
        return Ok(vec!["gaze".to_string()]);
    }
    let items: Vec<&str> = if let Some(s) = val.as_str() {
        vec![s]
    } else if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return Ok(vec!["gaze".to_string()]);
        }
        let mut list = Vec::with_capacity(arr.len());
        for entry in arr {
            let s = entry.as_str().ok_or_else(|| {
                PerceptionError("aspects entries must be strings".to_string())
            })?;
            list.push(s);
        }
        list
    } else {
        return Err(PerceptionError(
            "aspects must be a string or array of strings".to_string(),
        ));
    };

    let mut out = Vec::new();
    for item in items {
        let norm = item.trim().to_ascii_lowercase();
        if !VALID.contains(&norm.as_str()) {
            return Err(PerceptionError(format!(
                "unknown aspect \"{item}\"; expected one of gaze|color|hierarchy|density|qa|motion|horizons"
            )));
        }
        push_unique(&mut out, norm);
    }
    Ok(out)
}

fn format_mountain_summary(
    alignment: &MountainAlignment,
    only_on_mismatch: bool,
) -> Option<Value> {
    let ok = alignment.first_fixation_match && alignment.order_correlation >= 0.99;
    if only_on_mismatch && ok {
        return None;
    }
    let mut miss = Vec::new();
    if !alignment.first_fixation_match
        && let (Some(p), Some(e)) = (&alignment.predicted_first, &alignment.expected_first)
    {
        miss.push(format!("{p}>{e}"));
    }
    if let Some(drift) = &alignment.max_drift_region {
        push_unique(&mut miss, drift.clone());
    }
    Some(json!({ "ok": ok, "miss": miss }))
}

/// Build the compact, coordinate-free JIANGTUN v1 aspect-sliced JSON payload.
pub fn format_aspect_payload(
    decision: &ObservationDecision,
    snapshot: &PerceptionSnapshot,
    aspects: &[String],
    qa: Option<&Value>,
    debug: bool,
) -> Value {
    let mut flags = extract_perception_flags(snapshot);
    let qa_flags = qa.map(extract_qa_flags).unwrap_or_default();
    for f in &qa_flags {
        push_unique(&mut flags, f.clone());
    }

    let mut obj = serde_json::Map::new();
    obj.insert("v".to_string(), json!(decision.version));
    obj.insert("lvl".to_string(), json!(decision.level));
    obj.insert("wake".to_string(), json!(decision.wake_agent));
    if decision.level == "L1"
        && let Some(base) = decision.base_version
    {
        obj.insert("b".to_string(), json!(base));
    }
    obj.insert("flags".to_string(), json!(flags));

    let by_id: HashMap<&str, &RegionObservation> =
        snapshot.regions.iter().map(|r| (r.id.as_str(), r)).collect();

    for aspect in aspects {
        match aspect.as_str() {
            "gaze" => {
                if decision.level == "L0" && !debug {
                    obj.insert("gaze".to_string(), json!("same"));
                } else if decision.level == "L1" && !debug {
                    let mut d_map = serde_json::Map::new();
                    if let Some(delta) = &decision.delta {
                        for (id, &val) in &delta.delta {
                            let pct_delta = (val * 100.0).round() as i32;
                            d_map.insert(id.clone(), json!(pct_delta));
                        }
                    }
                    obj.insert("d".to_string(), Value::Object(d_map));
                    obj.insert("gaze".to_string(), json!(snapshot.scanpath));
                    if let Some(alignment) = &snapshot.alignment
                        && let Some(mtn) = format_mountain_summary(alignment, true)
                    {
                        obj.insert("mtn".to_string(), mtn);
                    }
                } else {
                    let gaze_rows: Vec<Value> = snapshot
                        .scanpath
                        .iter()
                        .filter_map(|id| by_id.get(id.as_str()).copied())
                        .map(|r| {
                            let display_id = if r.id.starts_with("hotspot-") && !r.zone.is_empty() {
                                format!("{}@{}", r.id, r.zone)
                            } else {
                                r.id.clone()
                            };
                            json!([display_id, r.weight_pct, r.driver])
                        })
                        .collect();
                    obj.insert("gaze".to_string(), Value::Array(gaze_rows));
                    if let Some(alignment) = &snapshot.alignment
                        && let Some(mtn) = format_mountain_summary(alignment, false)
                    {
                        obj.insert("mtn".to_string(), mtn);
                    }
                }
            }
            "color" => {
                let dom: Vec<Value> = snapshot
                    .color_feel
                    .dominant
                    .iter()
                    .map(|(hex, pct)| json!([hex, pct]))
                    .collect();
                obj.insert(
                    "color".to_string(),
                    json!({
                        "temp": snapshot.color_feel.temp,
                        "sat": snapshot.color_feel.sat_pct,
                        "dom": dom,
                        "pop": snapshot.color_feel.pop_regions,
                        "clash": snapshot.color_feel.clash_pairs,
                    }),
                );
            }
            "hierarchy" => {
                obj.insert(
                    "hierarchy".to_string(),
                    json!({
                        "tiers": snapshot.hierarchy_feel.tiers,
                        "sep": snapshot.hierarchy_feel.separation_pct,
                        "flat": snapshot.hierarchy_feel.flat_pairs,
                    }),
                );
            }
            "density" => {
                obj.insert(
                    "density".to_string(),
                    json!({
                        "info": snapshot.info_density_pct,
                        "clutter": snapshot.clutter_pct,
                        "crowded": snapshot.crowded_regions,
                        "quiet": snapshot.quiet_zones,
                    }),
                );
            }
            "qa" => {
                let ok = qa
                    .and_then(|q| q.get("ok"))
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let critical_count = qa
                    .and_then(|q| q.get("criticalCount"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                obj.insert(
                    "qa".to_string(),
                    json!({
                        "ok": ok,
                        "criticalCount": critical_count,
                        "flags": qa_flags,
                    }),
                );
            }
            "motion" => {
                if let Some(m) = &snapshot.motion_feel {
                    obj.insert(
                        "motion".to_string(),
                        json!({
                            "status": m.status,
                            "delta": m.delta_pct,
                            "whiplash": m.whiplash_pct,
                            "moving": m.moving_regions,
                            "unread": m.unread_regions,
                            "deadZone": m.dead_zone,
                            "saccades": m.saccades,
                        }),
                    );
                } else {
                    obj.insert(
                        "motion".to_string(),
                        json!({ "status": "static_frame", "segs": [] }),
                    );
                }
            }
            "horizons" => {
                if let Some(h) = &snapshot.horizons {
                    let fmt_vec = |v: &[(String, u8)]| -> Vec<Value> {
                        v.iter().map(|(id, pct)| json!([id, pct])).collect()
                    };
                    obj.insert(
                        "horizons".to_string(),
                        json!({
                            "1s": fmt_vec(&h.h1s),
                            "3s": fmt_vec(&h.h3s),
                            "7s": fmt_vec(&h.h7s),
                        }),
                    );
                } else {
                    obj.insert("horizons".to_string(), json!({ "status": "unavailable" }));
                }
            }
            _ => {}
        }
    }

    if debug {
        obj.insert(
            "debugSnapshot".to_string(),
            serde_json::to_value(snapshot).unwrap_or(Value::Null),
        );
    }

    Value::Object(obj)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_rgba(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&[r, g, b, 255]);
        }
        buf
    }

    fn fill_rect(buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, rw: u32, rh: u32, rgb: [u8; 3]) {
        for y in y0..(y0 + rh).min(h) {
            for x in x0..(x0 + rw).min(w) {
                let i = ((y * w + x) * 4) as usize;
                buf[i] = rgb[0];
                buf[i + 1] = rgb[1];
                buf[i + 2] = rgb[2];
                buf[i + 3] = 255;
            }
        }
    }

    fn fill_checkerboard(
        buf: &mut [u8],
        w: u32,
        h: u32,
        x0: u32,
        y0: u32,
        rw: u32,
        rh: u32,
        c0: [u8; 3],
        c1: [u8; 3],
    ) {
        for y in y0..(y0 + rh).min(h) {
            for x in x0..(x0 + rw).min(w) {
                let c = if (x + y) % 2 == 0 { c0 } else { c1 };
                let i = ((y * w + x) * 4) as usize;
                buf[i] = c[0];
                buf[i + 1] = c[1];
                buf[i + 2] = c[2];
                buf[i + 3] = 255;
            }
        }
    }

    fn rect_layer(id: &str, x: f32, y: f32, w: f32, h: f32, fill: &str) -> LayerBox {
        LayerBox {
            id: id.to_string(),
            kind: "rect".to_string(),
            x,
            y,
            w,
            h,
            fill: Some(fill.to_string()),
            is_media: false,
        }
    }

    #[test]
    fn high_frequency_checkerboard_does_not_outrank_clean_focal_shape() {
        let (w, h) = (128u32, 64u32);
        let layers = vec![
            rect_layer("noise", 8.0, 12.0, 40.0, 40.0, "#808080"),
            rect_layer("hero", 76.0, 12.0, 40.0, 40.0, "#FF4040"),
        ];

        let mut rgba = blank_rgba(w, h, 16, 16, 16);
        fill_checkerboard(&mut rgba, w, h, 8, 12, 40, 40, [0, 0, 0], [255, 255, 255]);
        fill_rect(&mut rgba, w, h, 76, 12, 40, 40, [255, 64, 64]);

        let backend = ClassicalPerceptionBackend;
        let snap = backend
            .observe(&PerceptionInput {
                canvas: CanvasSpec {
                    width: w,
                    height: h,
                    background: "#101010".to_string(),
                },
                layers: &layers,
                doc_revision: 1,
                rgba: &rgba,
                width: w,
                height: h,
                mountain: None,
            })
            .unwrap();

        let noise = snap.regions.iter().find(|r| r.id == "noise").unwrap();
        let hero = snap.regions.iter().find(|r| r.id == "hero").unwrap();
        assert!(
            hero.weight > noise.weight,
            "hero weight {} should exceed checkerboard noise weight {}",
            hero.weight,
            noise.weight
        );
        assert_eq!(snap.scanpath.first().map(String::as_str), Some("hero"));
    }

    #[test]
    fn canonical_snapshot_json_is_byte_identical_across_runs() {
        let (w, h) = (64u32, 64u32);
        let layers = vec![
            rect_layer("zeta", 40.0, 10.0, 16.0, 16.0, "#00FF00"),
            rect_layer("alpha", 10.0, 10.0, 20.0, 20.0, "#FF0000"),
        ];

        let mut rgba = blank_rgba(w, h, 0, 0, 0);
        fill_rect(&mut rgba, w, h, 10, 10, 20, 20, [255, 0, 0]);
        fill_rect(&mut rgba, w, h, 40, 10, 16, 16, [0, 255, 0]);

        let mountain = MountainExpectation::from_value(&json!(["alpha", "zeta"])).unwrap();
        let backend = ClassicalPerceptionBackend;
        let input = PerceptionInput {
            canvas: CanvasSpec {
                width: w,
                height: h,
                background: "#000000".to_string(),
            },
            layers: &layers,
            doc_revision: 3,
            rgba: &rgba,
            width: w,
            height: h,
            mountain: Some(&mountain),
        };
        let a = serde_json::to_string(&backend.observe(&input).unwrap()).unwrap();
        let b = serde_json::to_string(&backend.observe(&input).unwrap()).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn observation_store_transitions_l0_l1_l2_l3() {
        let base_snap = |rev: u64, w_a: f32, w_b: f32, alignment: Option<MountainAlignment>| {
            PerceptionSnapshot {
                schema_version: PERCEPTION_SCHEMA_VERSION,
                backend: "classical-v0".to_string(),
                doc_revision: rev,
                obs_version: 0,
                width: 64,
                height: 64,
                regions: vec![
                    RegionObservation {
                        id: "a".to_string(),
                        kind: "rect".to_string(),
                        bbox: [0.1, 0.1, 0.2, 0.2],
                        weight: w_a,
                        weight_pct: pct_u8(w_a),
                        driver: "L".to_string(),
                        zone: "TL".to_string(),
                        density: 0.5,
                        orientation: "horizontal".to_string(),
                    },
                    RegionObservation {
                        id: "b".to_string(),
                        kind: "rect".to_string(),
                        bbox: [0.6, 0.1, 0.2, 0.2],
                        weight: w_b,
                        weight_pct: pct_u8(w_b),
                        driver: "L".to_string(),
                        zone: "TR".to_string(),
                        density: 0.4,
                        orientation: "vertical".to_string(),
                    },
                ],
                scanpath: vec!["a".to_string(), "b".to_string()],
                transitions: vec![ScanpathTransition {
                    from: "a".to_string(),
                    to: "b".to_string(),
                    prob: 1.0,
                }],
                alignment,
                info_density_pct: 40,
                clutter_pct: 20,
                crowded_regions: vec!["a".to_string()],
                quiet_zones: vec!["BR".to_string()],
                color_feel: ColorFeeling::default(),
                hierarchy_feel: HierarchyFeeling::default(),
                horizons: None,
                motion_feel: None,
            }
        };

        let mut store = ObservationStore::new();

        // First observation -> L2 baseline snapshot.
        let d1 = store
            .record_and_decide(base_snap(1, 0.7, 0.3, None), "auto", 0)
            .unwrap();
        assert_eq!(d1.level, "L2");
        assert!(d1.wake_agent);
        assert!(d1.snapshot.is_some());

        // Unchanged -> L0 no wake.
        let d2 = store
            .record_and_decide(base_snap(2, 0.7, 0.3, None), "auto", 0)
            .unwrap();
        assert_eq!(d2.level, "L0");
        assert!(!d2.wake_agent);
        assert!(d2.delta.is_none());
        assert!(d2.snapshot.is_none());

        // Small shift above epsilon -> L1 compact delta.
        let d3 = store
            .record_and_decide(base_snap(3, 0.65, 0.35, None), "auto", 0)
            .unwrap();
        assert_eq!(d3.level, "L1");
        assert!(d3.wake_agent);
        assert!(d3.delta.is_some());
        assert!(d3.snapshot.is_none());

        // Trigger snapshot interval (5 deltas).
        let mut last_level = String::new();
        for i in 0..5u64 {
            let delta_shift = (i as f32 + 1.0) * 0.03;
            let d = store
                .record_and_decide(
                    base_snap(4 + i, 0.60 - delta_shift, 0.40 + delta_shift, None),
                    "auto",
                    0,
                )
                .unwrap();
            last_level = d.level;
        }
        assert_eq!(last_level, "L2");

        // Inverted mountain -> L3 with roi_hint.
        let inverted = MountainAlignment {
            first_fixation_match: false,
            expected_first: Some("b".to_string()),
            predicted_first: Some("a".to_string()),
            order_correlation: -1.0,
            max_drift_region: Some("b".to_string()),
            summary: "inverted".to_string(),
        };
        let d_l3 = store
            .record_and_decide(base_snap(20, 0.7, 0.3, Some(inverted)), "auto", 0)
            .unwrap();
        assert_eq!(d_l3.level, "L3");
        assert!(d_l3.wake_agent);
        assert!(d_l3.roi_hint.is_some());
        assert_eq!(d_l3.roi_hint.unwrap(), [0.6, 0.1, 0.2, 0.2]);

        // Unknown mode rejected.
        assert!(
            store
                .record_and_decide(base_snap(21, 0.7, 0.3, None), "bogus", 0)
                .is_err()
        );
    }

    #[test]
    fn mountain_alignment_matches_and_detects_reversal() {
        let mountain = MountainExpectation::from_value(&json!({
            "expected_path": [
                { "subject_id": "hero", "weight_band": "primary" },
                { "id": "headline" },
                "cta"
            ]
        }))
        .unwrap();

        let matched = compute_mountain_alignment(
            &["hero".into(), "headline".into(), "cta".into()],
            &mountain,
        );
        assert!(matched.first_fixation_match);
        assert!((matched.order_correlation - 1.0).abs() < 1e-4);
        assert!(matched.max_drift_region.is_none());

        let reversed = compute_mountain_alignment(
            &["cta".into(), "headline".into(), "hero".into()],
            &mountain,
        );
        assert!(!reversed.first_fixation_match);
        assert!((reversed.order_correlation - (-1.0)).abs() < 1e-4);
        assert!(reversed.max_drift_region.is_some());
    }

    #[test]
    fn driver_attribution_distinguishes_chroma_and_luma() {
        let (w, h) = (128u32, 64u32);
        let layers = vec![
            rect_layer("vivid_red", 10.0, 12.0, 40.0, 40.0, "#FF0000"),
            rect_layer("bright_gray", 76.0, 12.0, 40.0, 40.0, "#E0E0E0"),
        ];

        let mut rgba = blank_rgba(w, h, 24, 24, 24);
        fill_rect(&mut rgba, w, h, 10, 12, 40, 40, [255, 0, 0]);
        fill_rect(&mut rgba, w, h, 76, 12, 40, 40, [224, 224, 224]);

        let snap = ClassicalPerceptionBackend
            .observe(&PerceptionInput {
                canvas: CanvasSpec {
                    width: w,
                    height: h,
                    background: "#181818".to_string(),
                },
                layers: &layers,
                doc_revision: 1,
                rgba: &rgba,
                width: w,
                height: h,
                mountain: None,
            })
            .unwrap();

        let vivid = snap.regions.iter().find(|r| r.id == "vivid_red").unwrap();
        let gray = snap.regions.iter().find(|r| r.id == "bright_gray").unwrap();
        assert_eq!(vivid.driver, "C");
        assert_eq!(gray.driver, "L");
        assert_eq!(vivid.zone, "ML");
        assert_eq!(gray.zone, "MR");
    }

    #[test]
    fn aspect_slicing_is_coordinate_free_and_respects_cache_reuse() {
        let (w, h) = (64u32, 64u32);
        let layers = vec![rect_layer("hero", 12.0, 12.0, 28.0, 28.0, "#FF2020")];
        let mut rgba = blank_rgba(w, h, 16, 16, 16);
        fill_rect(&mut rgba, w, h, 12, 12, 28, 28, [255, 32, 32]);

        let backend = ClassicalPerceptionBackend;
        let mut store = ObservationStore::new();
        let rev = 1u64;
        let mhash = mountain_hash(None);

        let snap1 = backend
            .observe(&PerceptionInput {
                canvas: CanvasSpec {
                    width: w,
                    height: h,
                    background: "#101010".to_string(),
                },
                layers: &layers,
                doc_revision: rev,
                rgba: &rgba,
                width: w,
                height: h,
                mountain: None,
            })
            .unwrap();
        let d1 = store.record_and_decide(snap1, "auto", 0).unwrap();
        store.set_cache_key(rev, mhash);
        let cached1 = store.latest().unwrap();

        let gaze_only = parse_aspects(Some(&json!("gaze"))).unwrap();
        let p1 = format_aspect_payload(&d1, cached1, &gaze_only, None, false);
        assert_eq!(d1.level, "L2");
        assert_eq!(d1.version, 1);
        assert!(p1.get("gaze").is_some());
        assert!(p1.get("color").is_none());
        assert!(p1.get("hierarchy").is_none());
        assert!(p1.get("density").is_none());
        assert!(!serde_json::to_string(&p1).unwrap().contains("\"bbox\""));

        // Cache hit on same (rev, mountain_hash) -> L0, no wake.
        let cached2 = store.cached_for(rev, mhash).unwrap();
        let d2 = ObservationDecision {
            level: "L0".to_string(),
            wake_agent: false,
            reason: "cached snapshot reused".to_string(),
            base_version: Some(cached2.obs_version),
            version: cached2.obs_version,
            doc_revision: rev,
            delta: None,
            snapshot: None,
            roi_hint: None,
        };
        let color_only = parse_aspects(Some(&json!(["color"]))).unwrap();
        let p2 = format_aspect_payload(&d2, cached2, &color_only, None, false);
        assert_eq!(d2.level, "L0");
        assert!(!d2.wake_agent);
        assert_eq!(d2.version, 1);
        assert_eq!(p2["color"]["temp"], "warm");
        assert!(p2["color"].get("sat").is_some());
        assert!(p2["color"].get("dom").is_some());
        assert!(p2["color"].get("pop").is_some());
        assert!(!serde_json::to_string(&p2).unwrap().contains("\"bbox\""));

        let p3 = format_aspect_payload(&d2, cached2, &gaze_only, None, false);
        assert_eq!(p3["gaze"], "same");

        assert!(parse_aspects(Some(&json!(["bogus"]))).is_err());
    }

    #[test]
    fn horizons_aspect_and_1s_miss_flag() {
        let parsed = parse_aspects(Some(&json!(["gaze", "horizons"]))).unwrap();
        assert_eq!(parsed, vec!["gaze", "horizons"]);

        let snap = PerceptionSnapshot {
            schema_version: PERCEPTION_SCHEMA_VERSION,
            backend: "jiangtun-onnx-v1".to_string(),
            doc_revision: 1,
            obs_version: 1,
            width: 384,
            height: 384,
            regions: vec![
                RegionObservation {
                    id: "headline".to_string(),
                    kind: "text".to_string(),
                    bbox: [0.1, 0.1, 0.4, 0.2],
                    weight: 0.6,
                    weight_pct: 60,
                    driver: "L".to_string(),
                    zone: "TL".to_string(),
                    density: 0.3,
                    orientation: "horizontal".to_string(),
                },
                RegionObservation {
                    id: "sticker".to_string(),
                    kind: "rect".to_string(),
                    bbox: [0.6, 0.2, 0.2, 0.2],
                    weight: 0.4,
                    weight_pct: 40,
                    driver: "C".to_string(),
                    zone: "TR".to_string(),
                    density: 0.2,
                    orientation: "isotropic".to_string(),
                },
            ],
            scanpath: vec!["headline".to_string(), "sticker".to_string()],
            transitions: vec![],
            alignment: Some(MountainAlignment {
                first_fixation_match: true,
                expected_first: Some("headline".to_string()),
                predicted_first: Some("headline".to_string()),
                order_correlation: 1.0,
                max_drift_region: None,
                summary: "aligned".to_string(),
            }),
            info_density_pct: 20,
            clutter_pct: 15,
            crowded_regions: vec![],
            quiet_zones: vec!["BR".to_string()],
            color_feel: ColorFeeling::default(),
            hierarchy_feel: HierarchyFeeling::default(),
            horizons: Some(TemporalHorizons {
                h1s: vec![("sticker".to_string(), 55), ("headline".to_string(), 45)],
                h3s: vec![("headline".to_string(), 60), ("sticker".to_string(), 40)],
                h7s: vec![("headline".to_string(), 58), ("sticker".to_string(), 42)],
            }),
            motion_feel: Some(MotionFeeling {
                status: "scene_cut".to_string(),
                delta_pct: 38,
                whiplash_pct: 62,
                moving_regions: vec!["sticker".to_string()],
                unread_regions: vec!["headline".to_string()],
                dead_zone: false,
                saccades: vec!["sticker".to_string(), "headline".to_string()],
            }),
        };

        let flags = extract_perception_flags(&snap);
        assert!(flags.contains(&"!1S_MISS:sticker>headline".to_string()), "{flags:?}");
        assert!(flags.contains(&"!WHIPLASH".to_string()), "{flags:?}");
        assert!(flags.contains(&"!UNREAD:headline".to_string()), "{flags:?}");

        let decision = ObservationDecision {
            level: "L2".to_string(),
            wake_agent: true,
            reason: "baseline".to_string(),
            base_version: None,
            version: 1,
            doc_revision: 1,
            delta: None,
            snapshot: None,
            roi_hint: None,
        };
        let motion_aspects = parse_aspects(Some(&json!(["gaze", "horizons", "motion"]))).unwrap();
        let payload = format_aspect_payload(&decision, &snap, &motion_aspects, None, false);
        assert_eq!(payload["horizons"]["1s"][0], json!(["sticker", 55]));
        assert_eq!(payload["horizons"]["3s"][0], json!(["headline", 60]));
        assert_eq!(payload["horizons"]["7s"][0], json!(["headline", 58]));
        assert_eq!(payload["motion"]["status"], "scene_cut");
        assert_eq!(payload["motion"]["whiplash"], 62);
        assert_eq!(payload["motion"]["moving"][0], "sticker");
        assert_eq!(payload["motion"]["saccades"][0], "sticker");

        let mut no_hor = snap.clone();
        no_hor.horizons = None;
        no_hor.motion_feel = None;
        let payload_unavail = format_aspect_payload(&decision, &no_hor, &motion_aspects, None, false);
        assert_eq!(payload_unavail["horizons"]["status"], "unavailable");
        assert_eq!(payload_unavail["motion"]["status"], "static_frame");
    }
}
