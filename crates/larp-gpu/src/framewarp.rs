//! Experimental NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature ID 15).
//!
//! The look latch and pad polls publish coherent watermarks. At presentation,
//! estimate only the motion newer than the rendered view, with a radial angle
//! budget and an orbit inferred from recent camera positions. Keep UI unwarped.
//!
//! Attribution:
//! - The online axis calibrator and trust gate are ported from
//!   `chasmlol/reflex2-framewarp-reshade`.
//! - The camera tuning controls, mirrored margins and field experiment adapt
//!   `tomk134/vodka-fw` v0.7.0-fw4 (`02792df`, GPL-3.0-or-later).
//! - The stick velocity predictor (`cam_rate`, `stick_mean`), the mouse
//!   slow-pan smoother (`mouse_rate`, exact/rate blend), warp timing
//!   normalization (`span`), `slow_fade`, the eased calibrator weight and the
//!   enabled-mode defaults are adapted from `tomk134/vodka-fw` Build 21
//!   (commit `0ede3b2`, `patches/vodka-v0.7.3-framewarp.patch`,
//!   GPL-3.0-or-later) by tomk134 (`tomgks#1371` on Fluxer). VODKA keeps its
//!   own analytic field, fence-leased margin and tag-failure policy, and
//!   clears every predictor state on resets and missed presents.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlssfg::View;
use crate::host::Host;

pub(crate) mod field;
mod margin;

/// NVIDIA NGX Feature ID 15 (`NVSDK_NGX_Feature_Reserved15` = Reflex 2 Latewarp).
const NGX_FEATURE_LATEWARP: i32 = 15;

/// Selection mode (`settings.ini` `frame_warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled (default): zero overhead.
    Off = 0,
    /// Enabled: NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature 15).
    On = 1,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        if v == 0 { Self::Off } else { Self::On }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Self::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "reflex 2"
            | "latewarp" | "ngx" => Some(Self::On),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "Reflex 2",
        }
    }
}

/// Active mode (off until selected in settings.ini).
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<CameraTuning> = OnceLock::new();

// Adapted from tomk134/vodka-fw v0.7.0-fw4 (02792df) with the Build 21
// defaults (0ede3b2), both GPL-3.0-or-later.
// Both controls apply to prediction only. Keep training on the full observed motion.
// Both default to 0: moving the eye around the pivot uncovers a strip beside
// near objects (the character first) that the warp cannot fill, and a stick
// pushed sideways is rarely level, so its foretold pitch pushes a band without
// a picture onto the top or bottom of the screen.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CameraTuning {
    orbit: f64,
    stick_pitch: f64,
}

impl CameraTuning {
    fn parse(orbit: Option<&str>, stick_pitch: Option<&str>) -> Self {
        fn fraction(value: Option<&str>) -> f64 {
            value
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(0.0, |v| v.clamp(0.0, 1.0))
        }
        Self { orbit: fraction(orbit), stick_pitch: fraction(stick_pitch) }
    }
}

/// An on/off environment switch: `0|off|false|no` and `1|on|true|yes`.
/// Anything else (or unset) keeps `default`.
fn switch(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => false,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => true,
        _ => default,
    }
}

/// Tunables (initialized once from `LARP_FRAME_WARP_*`, live-updatable).
/// On unless `LARP_FRAME_WARP_WITH_FG` disables it: with DLSS-G running and this
/// off, no warp is ever recorded.
static WITH_FG: AtomicBool = AtomicBool::new(true);
/// Default 1.9 deg keeps `nvngx_latewarp.dll` on its clean single-pass gather kernel (<2.0 deg).
const DEFAULT_REACH_DEG: f32 = 1.9;
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(DEFAULT_REACH_DEG.to_bits());
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());

/// Parses `LARP_FRAME_WARP_MAX_DEG` using the same finite-and-clamped policy
/// across both the GPU runtime and the F10 settings display.
pub fn parse_reach_env(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|d| d.is_finite())
        .map(|d| d.clamp(0.5, 15.0))
}

/// The most the warp turns a frame (degrees, before the camera's, frame rate's
/// and zoom's shares): a valid `LARP_FRAME_WARP_MAX_DEG` wins, then the
/// setting, then 1.9. Always within `0.5..=15`.
fn resolve_reach(env: Option<&str>, setting: Option<f32>) -> f32 {
    env.and_then(parse_reach_env)
        .or(setting.filter(|d| d.is_finite()))
        .unwrap_or(DEFAULT_REACH_DEG)
        .clamp(0.5, 15.0)
}

/// `frame_warp_reach` from settings.ini or F10 (`None`: default 1.9 degrees).
/// `LARP_FRAME_WARP_MAX_DEG` takes precedence when it holds a number.
pub fn set_reach(degrees: Option<f32>) {
    let env = std::env::var("LARP_FRAME_WARP_MAX_DEG").ok();
    let reach = resolve_reach(env.as_deref(), degrees);
    if MAX_DEG_BITS.swap(reach.to_bits(), Ordering::Relaxed) != reach.to_bits() {
        tracing::info!(max_deg = reach, "frame warp: reach changed");
    }
}

/// Why Frame Warp is or is not warping, as of the last presented frame.
/// F9 and F10 read it so neither claims calibration while the warp is blocked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum WarpState {
    /// Armed: nothing to warp on the last frame (a still camera or a reset).
    Ready = 0,
    /// The last frame was warped.
    Active = 1,
    /// `nvngx_latewarp.dll` was not found.
    MissingDll = 2,
    /// NGX or feature 15 failed (sticky for this session).
    NgxFailed = 3,
    /// FSR or XeSS frame generation, or `LARP_FRAME_WARP_WITH_FG=0` under DLSS-G.
    BlockedByFg = 4,
    /// Streamline refused the distortion field (until resize).
    FieldRefused = 5,
    /// The picture is stretched to the window, which bypasses the warp.
    Stretched = 6,
    /// Mouse input is in use and its scale is not yet known.
    CalibratingMouse = 7,
}

impl WarpState {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Active,
            2 => Self::MissingDll,
            3 => Self::NgxFailed,
            4 => Self::BlockedByFg,
            5 => Self::FieldRefused,
            6 => Self::Stretched,
            7 => Self::CalibratingMouse,
            _ => Self::Ready,
        }
    }

    /// The warp still runs (or would, on the next turn).
    #[cfg(test)]
    pub(crate) fn working(self) -> bool {
        matches!(self, Self::Ready | Self::Active)
    }
}

static STATE: AtomicU8 = AtomicU8::new(WarpState::Ready as u8);
/// NGX allocation failed, or feature creation/evaluation failed on the main path.
static NGX_FAILED: AtomicBool = AtomicBool::new(false);

/// Records why the last frame was (not) warped. Ignored while Frame Warp is off.
pub(crate) fn note(state: WarpState) {
    if active() {
        STATE.store(state as u8, Ordering::Relaxed);
    }
}

/// A resize clears a refused field; the next frame states its own reason.
pub(crate) fn clear_field_refused() {
    let _ = STATE.compare_exchange(
        WarpState::FieldRefused as u8,
        WarpState::Ready as u8,
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
}

fn backend_blocker(dll_present: bool, failed: bool) -> Option<WarpState> {
    if !dll_present {
        Some(WarpState::MissingDll)
    } else if failed {
        Some(WarpState::NgxFailed)
    } else {
        None
    }
}

/// The reason with the conditions that hold regardless of the last frame.
fn current_state() -> WarpState {
    if let Some(reason) = backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)) {
        return reason;
    }
    if crate::xefg::presents() {
        return WarpState::BlockedByFg;
    }
    WarpState::from_u8(STATE.load(Ordering::Relaxed))
}

/// Lock states:
/// - `BLOCK_LOCKED`: set by `mouselook` when `LookInputBlock` locks camera look (cutscenes/minigames).
/// - `MENU_LOCKED`: set by `gameinput` while F10 settings menu or startup pipeline hold is active.
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);

pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Ordering::Relaxed);
}

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

/// Live telemetry counters (lock-free reads for expanded F9 overlay & F10 status).
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_AGE_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Initializes optional tuning overrides from `LARP_FRAME_WARP*` environment variables once.
pub fn init_from_env() {
    camera_tuning();
}

fn camera_tuning() -> &'static CameraTuning {
    ENV_INIT.get_or_init(|| {
        TRACE.store(std::env::var("LARP_FRAME_WARP_TRACE").as_deref() == Ok("1"), Ordering::Relaxed);
        let with_fg = std::env::var("LARP_FRAME_WARP_WITH_FG").ok();
        WITH_FG.store(switch(with_fg.as_deref(), true), Ordering::Relaxed);
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Ok(deg) = v.trim().parse::<f32>()
            && deg.is_finite()
        {
            MAX_DEG_BITS.store(deg.clamp(0.5, 15.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        let orbit = std::env::var("LARP_FRAME_WARP_ORBIT").ok();
        let pitch = std::env::var("LARP_FRAME_WARP_PITCH").ok();
        let tuning = CameraTuning::parse(orbit.as_deref(), pitch.as_deref());
        tracing::info!(
            with_fg = WITH_FG.load(Ordering::Relaxed),
            fg_field = fg_field(),
            orbit = tuning.orbit,
            stick_pitch = tuning.stick_pitch,
            edge_pad = edge_pad(),
            max_deg = f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)),
            input_delay_ms = f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)),
            "frame warp: effective tuning (LARP_FRAME_WARP_* overrides applied)"
        );
        tuning
    })
}

/// Selected only by the manual frame_warp entry in settings.ini.
pub fn set_mode(mode: Mode) {
    init_from_env();
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        GENERATION.fetch_add(1, Ordering::AcqRel);
        tracing::info!(mode = mode.label(), "frame warp: mode changed");
        // Each frame states its own reason again; sticky failures stay.
        STATE.store(WarpState::Ready as u8, Ordering::Relaxed);
        if mode == Mode::Off {
            WARPED_FRAMES.store(0, Ordering::Relaxed);
            SKIPPED_FRAMES.store(0, Ordering::Relaxed);
            LAST_GPU_US.store(0, Ordering::Relaxed);
            LAST_AGE_MS_X10.store(0, Ordering::Relaxed);
            LAST_WARP_DEG_X100.store(0, Ordering::Relaxed);
        }
    }
}

/// Current Frame Warp mode.
#[inline]
pub fn mode() -> Mode {
    init_from_env();
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Fast-path check: true when Reflex 2 Frame Warp is enabled.
#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

/// Whether `dlssfg::dispatched` should capture depth + camera inputs for Frame Warp.
#[inline]
pub(crate) fn wants_inputs() -> bool {
    active() && backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)).is_none()
}

/// Whether Frame Warp should also warp the HUDless frame when DLSS FG / MFG is on.
#[inline]
pub(crate) fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

/// The optional field describes a rotation around the eye. A translated
/// view needs depth-dependent disocclusion handling and cannot use it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WarpPath {
    Direct,
    FrameGeneration,
    RotationField,
}

impl WarpPath {
    pub(crate) fn for_generation(field: bool, refused: bool) -> Option<Self> {
        match (field, refused) {
            (false, _) => Some(Self::FrameGeneration),
            (true, false) => Some(Self::RotationField),
            (true, true) => None,
        }
    }

    fn radius(self, radius: f64) -> f64 {
        if self == Self::RotationField { 0.0 } else { radius }
    }
}

pub(crate) fn generation_path(refused: bool) -> Option<WarpPath> {
    if !with_fg_active() {
        return None;
    }
    WarpPath::for_generation(fg_field(), refused)
}

/// DLSS-G bidirectional distortion field (`LARP_FRAME_WARP_FG_FIELD`, on unless
/// `0|off|false|no`). Without it DLSS-G pairs a warped picture with unwarped
/// depth and motion vectors.
fn fg_field() -> bool {
    static FIELD: OnceLock<bool> = OnceLock::new();
    *FIELD.get_or_init(|| switch(std::env::var("LARP_FRAME_WARP_FG_FIELD").ok().as_deref(), true))
}

/// Default mirrored margin per edge, in output pixels.
const DEFAULT_EDGE_PAD: u32 = 96;

fn margin_pixels(value: Option<&str>) -> u32 {
    // Output pixels per edge (96 unless set; 0 disables), aligned to whole
    // compute groups. A value that is not a whole number keeps the default.
    value
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_EDGE_PAD)
        .min(256)
        / 8
        * 8
}

fn edge_pad() -> u32 {
    static PAD: OnceLock<u32> = OnceLock::new();
    *PAD.get_or_init(|| margin_pixels(std::env::var("LARP_FRAME_WARP_EDGE_PAD").ok().as_deref()))
}

/// Snapshot of live Reflex 2 Frame Warp metrics for the expanded F9 overlay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayStats {
    /// Why the last frame was (not) warped.
    pub(crate) state: WarpState,
    /// `LARP_FRAME_WARP_WITH_FG` (distinguishes the reasons for [`WarpState::BlockedByFg`]).
    pub(crate) with_fg: bool,
    pub(crate) gpu_us: u64,
    pub(crate) age_ms: f32,
    pub(crate) warp_deg: f32,
}

impl OverlayStats {
    fn now() -> Self {
        Self {
            state: current_state(),
            with_fg: WITH_FG.load(Ordering::Relaxed),
            gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
            age_ms: LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
            warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,
        }
    }

    /// The F10 status line.
    fn status(&self) -> String {
        match self.state {
            WarpState::MissingDll => "nvngx_latewarp.dll missing (Launcher -> Get Runtimes or copy to dlss/)".to_owned(),
            WarpState::NgxFailed => "NVIDIA Reflex 2 unavailable: NGX feature 15 failed (see log)".to_owned(),
            WarpState::BlockedByFg if !self.with_fg => {
                "Paused: frame generation is on and LARP_FRAME_WARP_WITH_FG=0".to_owned()
            }
            WarpState::BlockedByFg => "Paused: FSR/XeSS frame generation (use DLSS or turn it off)".to_owned(),
            WarpState::FieldRefused => "Paused: DLSS-G refused the distortion field (until resize)".to_owned(),
            WarpState::Stretched => "Paused: picture stretched to the window".to_owned(),
            WarpState::CalibratingMouse => "NVIDIA Reflex 2 (calibrating mouse...)".to_owned(),
            WarpState::Ready => "NVIDIA Reflex 2 ready (warps while the camera turns)".to_owned(),
            WarpState::Active if self.gpu_us > 0 => format!(
                "NVIDIA Reflex 2 (NGX) | {} us GPU | input age {:.1} ms | {:.2} deg",
                self.gpu_us, self.age_ms, self.warp_deg
            ),
            WarpState::Active => "NVIDIA Reflex 2 (NGX)".to_owned(),
        }
    }
}

/// Lock-free live snapshot for the expanded overlay (`None` when Frame Warp is Off).
#[inline]
pub(crate) fn overlay_stats() -> Option<OverlayStats> {
    active().then(OverlayStats::now)
}

/// Live status string for the in-game F10 menu.
pub fn status() -> String {
    overlay_stats().map(|s| s.status()).unwrap_or_default()
}

// ============================================================================
// 1. Live Raw Mouse + Controller Input Tracker & Online Camera Calibration
// ============================================================================

/// Fixed-point scale for integrated controller stick units (`sx * dt`, 1e-6 precision).
const STICK_SCALE: f64 = 1_000_000.0;

/// The longest interval over which one poll can stand for the held stick.
const STICK_FRESH_NS: u64 = 50_000_000;

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Snapshot of consumed raw mouse + stick totals captured right beside a frame's
/// camera in `dlssfg::dispatched()`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    /// Changes when a poll seeds a new continuous run of stick reports.
    stick_epoch: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub(crate) mouse_x: i64,
    pub(crate) mouse_y: i64,
    pub(crate) stick_x: i64,
    pub(crate) stick_y: i64,
}

/// Snapshot both axes and both devices under one lock at viewport capture.
pub(crate) fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    ConsumedInput {
        generation: GENERATION.load(Ordering::Acquire),
        first: FIRST_PERSON.load(Ordering::Relaxed),
        vehicle: VEHICLE.load(Ordering::Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

/// Called from `larp-hle::mouselook`'s dedicated raw-input thread on every `WM_INPUT`
/// mouse motion event while the mouse is captured and look is unlocked.
#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, y) = tracker.live_mouse;
    tracker.push_mouse(now_ns(), x + i64::from(dx), y + i64::from(dy));
}

pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

pub fn discard_mouse() {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        if tracker.live_mouse != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Called from `larp-hle::mouselook` when `LookInputBlock` locks or unlocks camera look.
#[inline]
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::modules::gameinput` while F10 settings menu or startup hold is active.
#[inline]
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::firstperson` when switching between 1st-person and 3rd-person.
#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Relaxed);
}

/// Called from `larp-hle::modules::gameinput` whenever a real controller state
/// is polled (`rx`, `ry` in `-1.0..=1.0`, up positive).
pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    if active() && !look_locked() {
        let generation = GENERATION.load(Ordering::Acquire);
        tracker.integrate_stick(now_ns(), generation, rx, ry);
    }
}

/// Radial deadzone + gentle quadratic curve for analog stick input.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

/// Median-window online axis calibrator with trust gate (ported from
/// `chasmlol/reflex2-framewarp-reshade`).
const CAL_WINDOW: usize = 15;
const CAL_MIN_SAMPLES: usize = 8;
const TRUST_MOST: i32 = 24;
const TRUST_ON: i32 = 10;
const TRUST_CUT: i32 = 3;

#[derive(Clone, Debug)]
pub(crate) struct AxisCalibrator {
    /// Learned radians per input unit (signed: automatically captures axis sign & Y-invert).
    per_unit: f64,
    known: bool,
    window: [f64; CAL_WINDOW],
    count: usize,
    next: usize,
    trust: i32,
    /// The weight the scale is used at (0 to 1): the trust's smoothstep, eased
    /// so trust won and lost a frame at a time does not shake the prediction
    /// (tomk134/vodka-fw Build 21).
    eased: f64,
    min_delta: f64,
    max_delta: f64,
    min_abs_per_unit: f64,
}

impl AxisCalibrator {
    fn new(min_delta: f64, max_delta: f64, min_abs_per_unit: f64) -> Self {
        Self {
            per_unit: 0.0,
            known: false,
            window: [0.0; CAL_WINDOW],
            count: 0,
            next: 0,
            trust: 0,
            eased: 0.0,
            min_delta,
            max_delta,
            min_abs_per_unit,
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_trusted(&self) -> bool {
        self.known && self.trust >= TRUST_ON
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn per_unit(&self) -> f64 {
        if self.is_trusted() { self.per_unit } else { 0.0 }
    }

    fn reset(&mut self) {
        *self = Self::new(self.min_delta, self.max_delta, self.min_abs_per_unit);
    }

    fn observe_mouse(&mut self, delta: f64, angle: f64, scale: f64, old: f64) {
        if (delta != 0.0 || self.known) && scale.is_finite() && scale.abs() >= self.min_abs_per_unit
            && (!self.known || (scale - old).abs() > 0.04 * old.abs())
        {
            self.reset();
            self.per_unit = scale;
            self.known = true;
            self.trust = 5;
        }
        self.measure(delta, angle);
    }

    fn weighted_scale(&self) -> f64 {
        if !self.known { return 0.0; }
        self.per_unit * self.eased
    }

    /// Updates calibration from one observed frame transition (`delta` input units
    /// produced `angle` radians of camera rotation), then eases the weight
    /// toward the trust's smoothstep: halfway down, 35% up per frame.
    pub(crate) fn measure(&mut self, delta: f64, angle: f64) {
        self.judge(delta, angle);
        let weight = (self.trust as f64 / TRUST_ON as f64).clamp(0.0, 1.0);
        let weight = weight * weight * (3.0 - 2.0 * weight);
        self.eased += (weight - self.eased) * if weight < self.eased { 0.5 } else { 0.35 };
    }

    fn judge(&mut self, delta: f64, angle: f64) {
        if delta.abs() < 1e-9 {
            // Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
            if angle.abs() > 0.01 {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
            return;
        }
        if self.known {
            let told = self.per_unit * delta;
            let off = (angle - told).abs();
            // Tolerance: up to 1.5 units + 20% of predicted turn (allows minor frame jitter
            // while rejecting wrong sensitivity, ADS zoom changes, or heavy 3P lag).
            let tol = (1.5 * self.per_unit.abs()).min(0.0025) + 0.20 * told.abs();
            if off <= tol {
                self.trust = (self.trust + 1).min(TRUST_MOST);
            } else {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
        }
        if delta.abs() < self.min_delta || delta.abs() > self.max_delta {
            return;
        }
        self.window[self.next] = angle / delta;
        self.next = (self.next + 1) % CAL_WINDOW;
        self.count = (self.count + 1).min(CAL_WINDOW);
        if self.count < CAL_MIN_SAMPLES {
            return;
        }
        let mut sorted = [0.0f64; CAL_WINDOW];
        sorted[..self.count].copy_from_slice(&self.window[..self.count]);
        sorted[..self.count].sort_by(f64::total_cmp);
        let middle = sorted[self.count / 2];
        let agree = sorted[..self.count]
            .iter()
            .filter(|&&v| (v - middle).abs() <= 0.15 * middle.abs())
            .count();
        if middle.abs() >= self.min_abs_per_unit && agree * 10 >= self.count * 6 {
            // A smoothed camera can lag input by several frames. Do not let
            // that transient reverse a known mouse axis or amplify it wildly.
            if self.known && self.min_delta >= 1.0 && !(0.15..=3.0).contains(&(middle / self.per_unit)) {
                return;
            }
            self.per_unit = middle;
            self.known = true;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

struct PoseTracker {
    tuning: CameraTuning,
    consumed: ConsumedInput,
    live_mouse: (i64, i64),
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_generation: u64,
    stick_rx: f32,
    stick_ry: f32,
    /// Online calibrators for raw mouse counts (yaw from dx, pitch from dy).
    mouse_yaw: AxisCalibrator,
    mouse_pitch: AxisCalibrator,
    /// The title's own camera turn rate (radians/s, right and up), smoothed
    /// the more the slower it turns, and when it was last measured. The stick
    /// is predicted from it: the title eases and accelerates its stick camera
    /// in ways no fixed stick gain follows (tomk134/vodka-fw Build 21).
    cam_rate: [f64; 2],
    cam_rate_ns: u64,
    /// Smoothed time between rendered frames (seconds, 0 before the first).
    frame_s: f64,
    /// Mean shaped stick deflection over the last frame (right and up).
    stick_mean: [f64; 2],
    /// Non-zero (`+1.0` or `-1.0`) when a stick reversal happened while camera
    /// inertia was still carrying the old direction; suppresses that old camera
    /// sign across consecutive frames until the camera reverses or stick stops.
    suppressed_cam_sign: [f64; 2],
    /// Smoothed time from a frame's consumed input to its warp (seconds, 0
    /// before the first), which the prediction is normalized to.
    span: f64,
    /// Previous real rendered camera & its consumed input snapshot.
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
}

impl PoseTracker {
    fn new(tuning: CameraTuning) -> Self {
        Self {
            tuning,
            consumed: ConsumedInput::default(),
            live_mouse: (0, 0),
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_generation: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            mouse_pitch: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            cam_rate: [0.0; 2],
            cam_rate_ns: 0,
            frame_s: 0.0,
            stick_mean: [0.0; 2],
            suppressed_cam_sign: [0.0; 2],
            span: 0.0,
            prev_view: None,
            prev_consumed: None,
        }
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.live_mouse;
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history.iter().rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    /// The previous report holds until this poll. POSE owns the timestamp,
    /// direction and both cumulative totals, so a snapshot sees them together.
    fn integrate_stick(&mut self, ts_ns: u64, generation: u64, rx: f32, ry: f32) {
        let prev_ts = self.consumed.stick_ts;
        if ts_ns == 0 || ts_ns < prev_ts {
            return;
        }
        let elapsed = ts_ns - prev_ts;
        if prev_ts == 0 || generation != self.stick_generation || elapsed > STICK_FRESH_NS {
            // Never charge the old direction across a pause or a look lock.
            self.consumed.stick_epoch = self.consumed.stick_epoch.wrapping_add(1);
        } else if elapsed != 0 {
            let dt = elapsed as f64 * 1e-9;
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            self.consumed.stick_x += (sx * dt * STICK_SCALE).round() as i64;
            self.consumed.stick_y += (sy * dt * STICK_SCALE).round() as i64;
        }
        self.consumed.stick_ts = ts_ns;
        self.stick_generation = generation;
        self.stick_rx = rx;
        self.stick_ry = ry;
    }

    /// Forgets everything learned from the camera's recent motion. Unlike
    /// tomk134's build, this also clears the stick velocity, frame time and
    /// warp timing estimates, so a missed present or camera cut never lets a
    /// stale rate lead the next frame.
    fn reset_prediction(&mut self) {
        self.orbit = Orbit::default();
        self.correction = [0.0; 2];
        self.cam_rate = [0.0; 2];
        self.cam_rate_ns = 0;
        self.frame_s = 0.0;
        self.stick_mean = [0.0; 2];
        self.suppressed_cam_sign = [0.0; 2];
        self.span = 0.0;
        self.mouse_history.clear();
        for a in [&mut self.mouse_yaw, &mut self.mouse_pitch] {
            a.reset();
        }
    }

    /// The mouse's turn rate (radians/s) from its last reports up to `cutoff`:
    /// over as many as make 16 counts and at least 8 ms, back to 150 ms, so a
    /// slow pan (a count every few milliseconds) reads as evenly as a fast one.
    /// `None` once the reports have stopped (adapted from tomk134/vodka-fw Build 21).
    fn mouse_rate(&self, cutoff: u64) -> Option<[f64; 2]> {
        let mut iter = self.mouse_history.iter().rev().skip_while(|s| s.ts_ns > cutoff);
        let last = iter.next()?;
        let gap = cutoff.saturating_sub(last.ts_ns);
        if gap >= 80_000_000 {
            return None;
        }
        let mut first = last;
        let mut reports = 0u64;
        for s in iter {
            let span = last.ts_ns.saturating_sub(s.ts_ns);
            if span > 150_000_000 {
                break;
            }
            first = s;
            reports += 1;
            let travel = ((last.x - s.x) as f64).hypot((last.y - s.y) as f64);
            if travel >= 16.0 && span >= 8_000_000 {
                break;
            }
        }
        let span = last.ts_ns.saturating_sub(first.ts_ns);
        if reports == 0 || span < 8_000_000 {
            return None;
        }
        // Stopped: nothing for three report intervals (at least 12 ms).
        if gap > (3 * span / reports).max(12_000_000) {
            return None;
        }
        let counts = [(last.x - first.x) as f64, (last.y - first.y) as f64];
        if counts == [0.0; 2] {
            return None;
        }
        let seconds = span.max(cutoff.saturating_sub(first.ts_ns).saturating_sub(2_000_000)) as f64 * 1e-9;
        Some([
            self.mouse_yaw.weighted_scale() * counts[0] / seconds,
            self.mouse_pitch.weighted_scale() * counts[1] / seconds,
        ])
    }

    /// The stick's turn rate (radians/s): the title camera's own last measured
    /// rate, scaled per axis by how the stick is held now against its mean over
    /// that frame. An axis released, reversed or barely held predicts nothing;
    /// one pushed further predicts up to 25% more. A stick report older than
    /// 50 ms or a camera rate older than 150 ms predicts nothing.
    fn stick_rate(&self, now: u64) -> [f64; 2] {
        if self.consumed.stick_ts == 0
            || now.saturating_sub(self.consumed.stick_ts) >= STICK_FRESH_NS
            || self.cam_rate_ns == 0
            || now.saturating_sub(self.cam_rate_ns) >= 150_000_000
        {
            return [0.0; 2];
        }
        let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
        let held = |now: f64, mean: f64| {
            if mean.abs() < 0.02 || now * mean <= 0.0 { 0.0 } else { (now / mean).min(1.25) }
        };
        let rate = [
            self.cam_rate[0] * held(sx, self.stick_mean[0]),
            self.cam_rate[1] * held(sy, self.stick_mean[1]) * self.tuning.stick_pitch,
        ];
        let part = slow_fade(rate[0].hypot(rate[1]));
        rate.map(|r| r * part)
    }

    fn missed_present(&mut self) {
        self.prev_view = None;
        self.prev_consumed = None;
        self.latest = None;
        self.reset_prediction();
    }

    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool) -> Prediction {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let Some((v, p)) = prev else { return Prediction::default() };
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        if reset || !c.compatible(p) || dt == 0 || dt > 120_000_000
            || yaw.hypot(pitch) > 0.61 || jump > 6.0 || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9
        {
            self.reset_prediction();
            return Prediction::default();
        }
        let mouse = [(c.mouse_x - p.mouse_x) as f64, (c.mouse_y - p.mouse_y) as f64];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        let observed = [yaw, pitch];
        let error = [yaw - self.correction[0], pitch - self.correction[1]];
        if stick == [0.0; 2] {
            self.mouse_yaw.observe_mouse(mouse[0], yaw, c.scale[0], p.scale[0]);
            self.mouse_pitch.observe_mouse(mouse[1], pitch, c.scale[1], p.scale[1]);
        }
        // The title camera's own turn rate. A slow pan is smoothed over about a
        // quarter second and a fast turn over about a frame: a rate's
        // unevenness is all there is to see on a slow pan, while a fast
        // turn's start and stop must be followed.
        let seconds = dt as f64 * 1e-9;
        self.frame_s = if self.frame_s == 0.0 { seconds } else { self.frame_s + (seconds - self.frame_s) * 0.1 };
        let frame_s = self.frame_s.max(1e-4);
        let seen = [yaw / frame_s, pitch / frame_s];
        let fresh = self.cam_rate_ns != 0 && now.saturating_sub(self.cam_rate_ns) < 150_000_000;
        let speed = seen[0].hypot(seen[1]).max(self.cam_rate[0].hypot(self.cam_rate[1])).to_degrees();
        let quick = ((speed - 4.0) / 36.0).clamp(0.0, 1.0);
        let follow = if fresh { 1.0 - (-seconds / (0.27 - 0.233 * quick)).exp() } else { 1.0 };
        let prev_stick_mean = self.stick_mean;
        // A frame can span two polls one time and three the next. Only the
        // mean uses report time. Camera motion still uses the frame interval.
        let continuous = c.stick_epoch == p.stick_epoch && p.stick_ts != 0;
        let sampled = continuous && c.stick_ts > p.stick_ts;
        let unchanged = continuous && c.stick_ts == p.stick_ts && stick == [0.0; 2]
            && now.saturating_sub(c.stick_ts) < STICK_FRESH_NS;
        let new_stick_mean = if sampled {
            let stick_s = (c.stick_ts - p.stick_ts) as f64 * 1e-9;
            stick.map(|axis| axis / stick_s)
        } else if unchanged {
            // No new integral is not a release. Keep the last direction for
            // reversal suppression, but do not extrapolate it again below.
            prev_stick_mean
        } else if p.stick_ts == 0 && c.stick_ts == 0 {
            stick.map(|axis| axis / seconds)
        } else {
            // First poll, regressed clock, stale report or a broken span.
            [0.0; 2]
        };
        for i in 0..2 {
            let stick_reversed = prev_stick_mean[i] * new_stick_mean[i] < 0.0;
            if self.suppressed_cam_sign[i] != 0.0 {
                if new_stick_mean[i].abs() < 0.02 || stick_reversed {
                    self.suppressed_cam_sign[i] = 0.0;
                } else if seen[i] * self.suppressed_cam_sign[i] > 0.0 || (unchanged && seen[i] == 0.0) {
                    // Camera inertia is still turning in the old pre-reversal
                    // direction; keep velocity suppressed across consecutive frames.
                    self.cam_rate[i] = 0.0;
                    continue;
                } else {
                    self.suppressed_cam_sign[i] = 0.0;
                    self.cam_rate[i] = seen[i];
                    continue;
                }
            }
            if self.cam_rate[i] * seen[i] < 0.0 {
                // Camera reversed direction on this axis: snap immediately instead of
                // letting the opposite-sign EMA lead in the old direction.
                self.cam_rate[i] = seen[i];
            } else if stick_reversed {
                // Stick reversed while camera inertia still carries the old sign:
                // suppress that old direction until the camera actually reverses.
                let old_sign = if self.cam_rate[i] != 0.0 {
                    self.cam_rate[i].signum()
                } else if seen[i] != 0.0 {
                    seen[i].signum()
                } else {
                    0.0
                };
                self.suppressed_cam_sign[i] = old_sign;
                self.cam_rate[i] = 0.0;
            } else {
                self.cam_rate[i] += (seen[i] - self.cam_rate[i]) * follow;
            }
        }
        self.cam_rate_ns = now;
        self.stick_mean = new_stick_mean;
        let input_turn = mouse != [0.0; 2] || stick != [0.0; 2];
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, input_turn);
        }
        // Prefer a newer validated viewport if the render thread has advanced.
        // Its consumed watermark replaces the old one for the residual only.
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0 && b.compatible(c) && b.frame_ns > c.frame_ns && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000 && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15 && d < 0.6 && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [(mx - b.mouse_x) as f64, (my - b.mouse_y) as f64];
        // Unconsumed polls plus the held stick's extrapolation: whether the
        // stick still drives the camera, not how far it turns it.
        let mut pad = [(self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
                       (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE];
        let elapsed = now.saturating_sub(self.consumed.stick_ts);
        if self.consumed.stick_ts != 0 && elapsed < STICK_FRESH_NS {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let use_mouse = remaining != [0.0; 2] || (pad == [0.0; 2]
            && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let ts = if use_mouse { b.mouse_ts } else { b.stick_ts };
        // The warp runs a few milliseconds earlier or later after the frame's
        // input from one frame to the next while frames are shown at an even
        // pace: predict the turn of the smoothed, even time.
        let consumed = if use_mouse { c.mouse_ts } else { c.stick_ts };
        let span = now.saturating_sub(consumed) as f64 * 1e-9;
        let mut even = 1.0;
        if consumed > 0 && span > 0.002 && span < 0.1 {
            self.span = if self.span == 0.0 { span } else { self.span + (span - self.span) * 0.08 };
            even = (self.span / span).clamp(0.6, 1.6);
        }
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            // The even time from the input this is predicted from (this frame's
            // or a newer frame's) to the warp.
            let whole = if self.span > 0.0 { self.span } else { span.min(0.1) };
            let reach = if span > 0.0 {
                whole * (now.saturating_sub(ts) as f64 * 1e-9 / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let turn = if use_mouse {
                // Many counts are the turn itself. A few are one count more or
                // less from frame to frame, a large part of a slow pan's step:
                // there the turn is the mouse's rate over the even time.
                let rate = self.mouse_rate(now.saturating_sub(delay)).unwrap_or([0.0; 2]);
                let exact = ((remaining[0].hypot(remaining[1]) - 2.0) / 6.0).clamp(0.0, 1.0);
                let scale = [self.mouse_yaw.weighted_scale(), self.mouse_pitch.weighted_scale()];
                let turn: [f64; 2] = std::array::from_fn(|i| {
                    exact * scale[i] * remaining[i] * even + (1.0 - exact) * rate[i] * reach
                });
                let part = if reach > 0.0 { slow_fade(turn[0].hypot(turn[1]) / reach) } else { 1.0 };
                turn.map(|t| t * part)
            } else if pad != [0.0; 2] && sampled && self.consumed.stick_epoch == c.stick_epoch {
                self.stick_rate(now).map(|r| r * reach)
            } else {
                [0.0; 2]
            };
            for i in 0..2 {
                raw[i] += turn[i];
            }
        }
        // Reduce the spatial budget at longer native frame intervals. Smooth
        // changes to the correction, never the underlying rendered camera.
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile * self.budget * zoom;
        let goal = radial_clamp(raw, limit);
        for i in 0..2 {
            let old = self.correction[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            self.correction[i] += (goal[i] - old) * weight;
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        // The stick needs no calibration. The mouse does, until its scale is
        // known and held.
        let trusted = newer.is_some() || !use_mouse
            || [&self.mouse_yaw, &self.mouse_pitch].iter().any(|a| a.known && a.eased > 0.05);
        // At zero, rotate in place. orbit_view still limits the resulting shift to 5 cm.
        Prediction { turn: self.correction, radius: self.orbit.effective() * self.tuning.orbit, trusted,
            // Only a mouse that has ever moved can be calibrating.
            calibrating: !trusted && !self.mouse_history.is_empty(),
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            observed, error, raw, newer: newer.is_some() }
    }
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

pub(crate) fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.latest = view.map(|v| (v, c));
}

/// A submitted miss reached presentation. An abandoned recording or an
/// earlier miss superseded on the same present does not take this path.
pub(crate) fn missed_present() {
    POSE.lock().unwrap_or_else(|e| e.into_inner()).missed_present();
}

#[derive(Default)]
struct Prediction {
    turn: [f64; 2],
    radius: f64,
    age_ms: f64,
    trusted: bool,
    /// Mouse input in use, its scale not yet known.
    calibrating: bool,
    observed: [f64; 2],
    error: [f64; 2],
    raw: [f64; 2],
    newer: bool,
}

/// The part of a predicted turn that is made, by its speed (radians/s): none
/// under 1 deg/s, all of it from 4 deg/s, smoothstep between. A lead that small
/// cannot be seen, and its unevenness can (tomk134/vodka-fw Build 21).
fn slow_fade(speed: f64) -> f64 {
    let t = ((speed.to_degrees() - 1.0) / 3.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 { return [0.0; 2]; }
    turn.map(|x| x * soft_clamp(mag, limit) / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

// For an orbit around a fixed pivot, position = pivot + radius * camera_back.
// Reject poorly explained translation and inconsistent radius estimates.
#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 { self.confidence *= 0.65; }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

static POSE: LazyPose = LazyPose::new();

struct LazyPose(OnceLock<Mutex<PoseTracker>>);
impl LazyPose {
    const fn new() -> Self {
        Self(OnceLock::new())
    }
    fn get(&self) -> &Mutex<PoseTracker> {
        self.0.get_or_init(|| Mutex::new(PoseTracker::new(*camera_tuning())))
    }
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
        self.get().lock()
    }

}

// ============================================================================
// 2. Camera Geometry & Matrix Helpers
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks saturate smoothly below `limit`.
#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Yaw around world Z and pitch from elevation, matching orbit_view.
pub(crate) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1])
        .atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// Builds a target [`View`] rotated from `rendered` by `(yaw_right_rad, pitch_up_rad)`.
#[cfg(test)]
fn build_target_view(rendered: &View, yaw: f64, pitch: f64) -> View {
    orbit_view(rendered, yaw, pitch, 0.0)
}

fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    // Keep the inferred pivot stationary. Bound translation at 5 cm even
    // if a noisy radius estimate coincides with a fast turn.
    let shift = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos0 = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos0[0], pos0[1], pos0[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [-dot3(pos0, right2), -dot3(pos0, up2), -dot3(pos0, back2), 1.0],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

// ============================================================================
// 3. NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & Direct NGX Backend
// ============================================================================

/// Searches standard VODKA and NVIDIA NGX folders for `nvngx_latewarp.dll`.
pub fn latewarp_dll_path() -> Option<PathBuf> {
    latewarp_dll().map(Path::to_path_buf)
}

fn latewarp_dll() -> Option<&'static Path> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        candidates.push(PathBuf::from(trimmed));
                    }
                }
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.to_path_buf());
                candidates.push(dir.join("dlss"));
                candidates.push(dir.join("streamline"));
            }
            for dir in &candidates {
                let dll = dir.join("nvngx_latewarp.dll");
                if dll.is_file() {
                    return Some(dll);
                }
            }
            let ota_root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
            if let Some(found) = find_file_recursive(ota_root, "nvngx_latewarp.dll", 4) {
                return Some(found);
            }
            None
        })
        .as_deref()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// Directory containing `nvngx_latewarp.dll`, used by `dlss::prepare` to add it
/// to NGX's `CommonInfo.PathListInfo`.
pub(crate) fn latewarp_search_dir() -> Option<String> {
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    /// Stable storage for the 4 camera matrices passed by pointer to NGX Evaluate.
    mats: [[f32; 16]; 4],
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

// Both paths allocate the same NGX parameters. Distinguish allocation
// failure from unsupported margin layouts before considering a fallback.
fn init_backend<T>(
    dll: Option<&Path>,
    failed: &AtomicBool,
    allocate: impl FnOnce(&Path) -> Option<T>,
) -> Option<T> {
    let state = allocate(dll?);
    if state.is_none() {
        failed.store(true, Ordering::Relaxed);
    }
    state
}

impl NgxLatewarpState {
    fn new() -> Option<Self> {
        init_backend(latewarp_dll(), &NGX_FAILED, Self::allocate)
    }

    fn allocate(dll: &Path) -> Option<Self> {
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export, writes valid parameter block pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): AllocateParameters failed"
            );
            return None;
        }
        tracing::info!(
            dll = %dll.display(),
            "frame warp: NVIDIA Reflex 2 NGX backend initialized (feature 15, 4-matrix gather path)"
        );
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            mats: [[0.0; 16]; 4],
            failed: false,
        })
    }

    fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: handle created by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map {
            params: self.params,
            layout: ngx.layout,
        };

        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                // SAFETY: caller ensures GPU idle on resize.
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid command list, feature ID 15, live params.
            let r = unsafe {
                (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle)
            };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(
                    result = format_args!("{r:#x}"),
                    width = out_size[0],
                    height = out_size[1],
                    "frame warp (Reflex 2): CreateFeature(15) failed"
                );
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
            tracing::info!(
                width = out_size[0],
                height = out_size[1],
                "frame warp (Reflex 2): NGX feature 15 created"
            );
        }

        // Populate the 4 row-major camera matrices and leave `Latewarp.MatrixBuffer`
        // null so `nvngx_latewarp.dll` selects Kernel D (clean single-pass gather,
        // no scatter holes or blue-noise dither) whenever rotation < 2.0 deg.
        self.mats[0] = to_f32_16(&target.from_world);
        self.mats[1] = to_f32_16(&target.to_clip);
        self.mats[2] = to_f32_16(&rendered.from_world);
        self.mats[3] = to_f32_16(&rendered.to_clip);

        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());

        map.set_pointer(c"Latewarp.WorldToViewMatrix", self.mats[0].as_ptr().cast());
        map.set_pointer(c"Latewarp.ViewToClipMatrix", self.mats[1].as_ptr().cast());
        map.set_pointer(
            c"Latewarp.PrevRenderedWorldToViewMatrix",
            self.mats[2].as_ptr().cast(),
        );
        map.set_pointer(
            c"Latewarp.PrevRenderedViewToClipMatrix",
            self.mats[3].as_ptr().cast(),
        );

        let set_rect = |bx: &std::ffi::CStr,
                        by: &std::ffi::CStr,
                        bw: &std::ffi::CStr,
                        bh: &std::ffi::CStr,
                        w: u32,
                        h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS,
        // `self.mats` lives throughout the evaluate call.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): EvaluateFeature failed"
            );
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: params allocated by `ngx.allocate`.
            unsafe { (ngx.destroy)(self.params) };
        }
    }
}

// ============================================================================
// 4. GPU Timestamp Timer & Frame Warp Engine
// ============================================================================

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    ptr: *const u64,
    freq: u64,
    has_sample: bool,
}

// SAFETY: accessed strictly under `ENGINE` mutex.
unsafe impl Send for GpuTimer {}

impl GpuTimer {
    fn new(host: &Host) -> Option<Self> {
        let freq = host.graphics_timestamp_frequency()?;
        let qdesc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap desc.
        unsafe { host.device.CreateQueryHeap(&qdesc, &mut heap) }.ok()?;
        let heap = heap?;
        let rheap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation & persistent map.
        unsafe {
            host.device.CreateCommittedResource(
                &rheap,
                D3D12_HEAP_FLAG_NONE,
                &rdesc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .ok()?;
        let readback = readback?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        // SAFETY: persistent readback mapping.
        unsafe { readback.Map(0, Some(&range), Some(&mut ptr)) }.ok()?;
        Some(Self {
            heap,
            readback,
            ptr: ptr.cast::<u64>(),
            freq,
            has_sample: false,
        })
    }

    fn read_last_us(&self) -> Option<u32> {
        if !self.has_sample || self.freq == 0 {
            return None;
        }
        // SAFETY: mapped readback buffer holds 2 u64 timestamps.
        let (t0, t1) = unsafe { (*self.ptr, *self.ptr.add(1)) };
        if t1 > t0 {
            let us = ((t1 - t0) as f64 * 1_000_000.0 / self.freq as f64).round() as u32;
            (us <= 50_000).then_some(us)
        } else {
            None
        }
    }

    unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
    }

    unsafe fn end(&mut self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(
                &self.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.readback,
                0,
            );
        }
        self.has_sample = true;
    }
}

/// Inputs captured from `dlssfg` for a single presenting frame.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
    pub(crate) consumed: ConsumedInput,
}

/// Keep even a rejected warp's recorded resources until this list completes.
#[derive(Default)]
pub(crate) struct WarpWork {
    pub(crate) output: Option<ID3D12Resource>,
    margin: Option<margin::Hold>,
}

struct FrameWarpEngine {
    margin: margin::Margin,
    ngx: Option<NgxLatewarpState>,
    output: Option<ID3D12Resource>,
    out_size: [u32; 2],
    out_fmt: DXGI_FORMAT,
    timer: Option<GpuTimer>,
    frame_counter: u64,
    last_log: Option<Instant>,
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for FrameWarpEngine {}

impl FrameWarpEngine {
    fn new() -> Self {
        Self {
            margin: margin::Margin::default(),
            ngx: None,
            output: None,
            out_size: [0, 0],
            out_fmt: DXGI_FORMAT_UNKNOWN,
            timer: None,
            frame_counter: 0,
            last_log: None,
        }
    }

    fn ensure_output(&mut self, device: &ID3D12Device, size: [u32; 2], fmt: DXGI_FORMAT) -> bool {
        if self.output.is_some() && self.out_size == size && self.out_fmt == fmt {
            return true;
        }
        self.output = None;
        let uav_fmt = uav_compatible_format(fmt);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: uav_fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain UAV-capable default-heap texture creation.
        if unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                None,
                &mut out,
            )
        }
        .is_err()
        {
            return false;
        }
        if let Some(t) = &out {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
        }
        self.output = out;
        self.out_size = size;
        self.out_fmt = fmt;
        true
    }

    fn before_resize(&mut self) {
        self.margin.before_resize();
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        self.output = None;
        self.out_size = [0, 0];
    }
}

static ENGINE: OnceLock<Mutex<FrameWarpEngine>> = OnceLock::new();

/// Releases resolution-dependent Frame Warp textures before swapchain resize.
pub(crate) fn before_resize() {
    // A previously active engine can still own the old size after a toggle.
    if let Some(engine) = ENGINE.get() && let Ok(mut eng) = engine.lock() {
        eng.before_resize();
    }
}

fn uav_compatible_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

fn transition(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A recorded margin pass owns the list even on failure. Only a pass that
/// recorded nothing can fall back this frame. Keep the main handle lazy.
fn evaluate_with_fallback<T>(
    padded: Option<bool>,
    main: &mut Option<T>,
    failed: &AtomicBool,
    init: impl FnOnce() -> Option<T>,
    evaluate: impl FnOnce(&mut T) -> bool,
) -> bool {
    if let Some(ok) = padded {
        return ok;
    }
    if failed.load(Ordering::Relaxed) {
        return false;
    }
    let main = match main {
        Some(state) => state,
        None => {
            let Some(state) = init() else { return false };
            main.insert(state)
        }
    };
    let ok = evaluate(main);
    if !ok {
        failed.store(true, Ordering::Relaxed);
    }
    ok
}

/// Records NVIDIA Reflex 2 Frame Warp on `list`, warping the HUDless 3D scene
/// (original layouts restored on exit) into a UAV output
/// texture left in `COPY_SOURCE` for the caller to copy to the swapchain back
/// buffer before HUD/UI compositing. Only a returned target view authorizes
/// using work.output. Retain work through the submission fence on all paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    path: WarpPath,
    work: &mut WarpWork,
) -> Option<View> {
    if mode() == Mode::Off {
        return None;
    }
    if path != WarpPath::Direct && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        note(WarpState::BlockedByFg);
        return None;
    }

    let now = now_ns();
    let delay_ns =
        (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;

    let c = inputs.consumed;
    let pred = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let reset = inputs.reset || look_locked() || c.generation != GENERATION.load(Ordering::Acquire)
            || c.first != FIRST_PERSON.load(Ordering::Relaxed) || c.vehicle != VEHICLE.load(Ordering::Relaxed);
        tracker.predict(&inputs.view, c, now, delay_ns, reset)
    };
    // Until this frame is warped: a sticky failure, a mouse being learned, or
    // armed and waiting for a turn.
    note(if NGX_FAILED.load(Ordering::Relaxed) {
        WarpState::NgxFailed
    } else if pred.calibrating {
        WarpState::CalibratingMouse
    } else {
        WarpState::Ready
    });
    let [dyaw, dpitch] = pred.turn;
    let turn_deg = dyaw.hypot(dpitch).to_degrees();
    let age_ms = pred.age_ms;
    LAST_AGE_MS_X10.store((age_ms * 10.0).round() as u32, Ordering::Relaxed);
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    if TRACE.load(Ordering::Relaxed) {
        tracing::info!(frame_ns = c.frame_ns, mouse_ns = c.mouse_ts, pad_ns = c.stick_ts,
            first = c.first, vehicle = c.vehicle, observed = ?pred.observed, raw = ?pred.raw,
            applied = ?pred.turn, next_frame_residual = ?pred.error, radius = path.radius(pred.radius),
            newer = pred.newer, trusted = pred.trusted, age_ms, "frame warp: camera trace (radians)");
    }

    if turn_deg < 0.02 {
        return None;
    }

    let mut eng = ENGINE.get_or_init(|| Mutex::new(FrameWarpEngine::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(reason) = backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)) {
        note(reason);
        return None;
    }
    if !eng.ensure_output(&host.device, out_size, color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();

    let target_view = orbit_view(&inputs.view, dyaw, dpitch, path.radius(pred.radius));
    work.output = Some(output.clone());

    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    if eng.timer.is_none() {
        eng.timer = GpuTimer::new(host);
    }
    if let Some(ref timer) = eng.timer
        && let Some(us) = timer.read_last_us()
    {
        LAST_GPU_US.store(us, Ordering::Relaxed);
    }
    let time_this = eng.frame_counter % 8 == 1 && eng.timer.is_some();

    let hudless_tex = &shown.texture;
    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
    crate::barriers::record_textures(list, &read);
    // SAFETY: valid open graphics command list, live resources, states restored before return.
    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);

        if time_this && let Some(ref timer) = eng.timer {
            timer.begin(list);
        }
    }

    let pad = edge_pad();
    let padded = if pad == 0 {
        None
    } else {
        eng.margin.record(host, list, hudless_tex, &output, inputs, &target_view, pad)
    };
    let padded = padded.map(|(ok, hold)| {
        work.margin = Some(hold);
        ok
    });
    let ok = evaluate_with_fallback(
        padded,
        &mut eng.ngx,
        &NGX_FAILED,
        NgxLatewarpState::new,
        |ngx| ngx.evaluate(
            list,
            hudless_tex,
            &inputs.depth,
            &output,
            out_size,
            inputs.depth_size,
            inputs.depth_inverted,
            &target_view,
            &inputs.view,
        ),
    );

    // SAFETY: restore the output to its resting copy state on either result.
    unsafe {
        if time_this && let Some(ref mut timer) = eng.timer {
            timer.end(list);
        }
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    crate::barriers::record_textures(list, &unread);

    if !ok {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        if NGX_FAILED.load(Ordering::Relaxed) {
            note(WarpState::NgxFailed);
        }
        return None;
    }

    note(WarpState::Active);
    let warped = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let should_log = eng
        .last_log
        .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5));
    if should_log {
        eng.last_log = Some(Instant::now());
        tracing::info!(
            gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
            age_ms = format_args!("{age_ms:.1}"),
            warp_deg = format_args!("{turn_deg:.2}"),
            warped,
            first_person = FIRST_PERSON.load(Ordering::Relaxed),
            "frame warp (Reflex 2): telemetry"
        );
    }

    Some(target_view)
}

#[cfg(test)]
mod camera_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experimental_paths_preserve_default_and_reject_failed_fields() {
        assert_eq!(WarpPath::for_generation(false, false), Some(WarpPath::FrameGeneration));
        assert_eq!(WarpPath::for_generation(true, false), Some(WarpPath::RotationField));
        assert_eq!(WarpPath::for_generation(true, true), None);
        assert_eq!(WarpPath::Direct.radius(2.0), 2.0);
        assert_eq!(WarpPath::FrameGeneration.radius(2.0), 2.0);
        assert_eq!(WarpPath::RotationField.radius(2.0), 0.0);
        // Unset or not a whole number: the 96 px default. Explicit 0 disables.
        for value in [None, Some(""), Some("-96"), Some("NaN"), Some("bad")] {
            assert_eq!(margin_pixels(value), 96, "{value:?}");
        }
        for value in [Some("0"), Some(" 0 "), Some("1"), Some("7")] {
            assert_eq!(margin_pixels(value), 0, "{value:?}");
        }
        assert_eq!(margin_pixels(Some(" 96 ")), 96);
        assert_eq!(margin_pixels(Some("99")), 96);
        assert_eq!(margin_pixels(Some("1024")), 256);
    }

    #[test]
    fn enabled_mode_defaults_combine_with_dlss_g_and_switches_still_disable() {
        // MODE itself stays off by default.
        assert_eq!(Mode::from_u8(Mode::Off as u8), Mode::Off);
        // WITH_FG and FG_FIELD: on unless explicitly disabled.
        assert!(switch(None, true));
        for off in ["0", "off", " FALSE ", "no"] {
            assert!(!switch(Some(off), true), "{off}");
        }
        for on in ["1", "on", "True", "yes"] {
            assert!(switch(Some(on), false), "{on}");
        }
        for other in ["", "2", "maybe"] {
            assert!(switch(Some(other), true) && !switch(Some(other), false), "{other}");
        }
    }

    #[test]
    fn reach_prefers_a_valid_environment_value_then_the_setting_then_1_9() {
        assert_eq!(resolve_reach(None, None), 1.9);
        assert_eq!(resolve_reach(None, Some(3.0)), 3.0);
        assert_eq!(resolve_reach(Some(" 2.5 "), Some(3.0)), 2.5);
        assert_eq!(resolve_reach(Some("bad"), Some(3.0)), 3.0);
        assert_eq!(resolve_reach(Some("NaN"), None), 1.9);
        assert_eq!(resolve_reach(None, Some(f32::INFINITY)), 1.9);
        assert_eq!(resolve_reach(None, Some(0.1)), 0.5);
        assert_eq!(resolve_reach(Some("40"), None), 15.0);
    }

    #[test]
    fn slow_fade_suppresses_invisible_leads_and_keeps_visible_ones() {
        let deg = |d: f64| d.to_radians();
        assert_eq!(slow_fade(0.0), 0.0);
        assert_eq!(slow_fade(deg(0.9)), 0.0);
        assert_eq!(slow_fade(deg(1.0)), 0.0);
        assert!((slow_fade(deg(2.5)) - 0.5).abs() < 1e-9);
        assert_eq!(slow_fade(deg(4.0)), 1.0);
        assert_eq!(slow_fade(deg(90.0)), 1.0);
        assert_eq!(slow_fade(-deg(90.0)), 0.0, "callers pass a magnitude");
        let mut last = 0.0;
        for d in 0..=50 {
            let f = slow_fade(deg(f64::from(d) * 0.1));
            assert!(f >= last);
            last = f;
        }
    }

    #[test]
    fn calibrator_weight_eases_up_and_down_without_jumps() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        let scale = 0.001;
        let mut last = 0.0;
        let mut steps = 0;
        for _ in 0..40 {
            cal.measure(20.0, 20.0 * scale);
            let w = cal.weighted_scale() / scale;
            assert!(w >= last - 1e-12 && w - last <= 0.35 + 1e-9, "{last} -> {w}");
            if w > 0.0 && w < 0.95 {
                steps += 1;
            }
            last = w;
        }
        assert!(cal.is_trusted() && last > 0.99 && steps >= 4, "{last} after {steps} steps");
        // Misses cut trust by 3 a frame; the weight then decays at most
        // halfway a frame instead of dropping to zero.
        let mut fell = false;
        for _ in 0..24 {
            cal.measure(20.0, -20.0 * scale);
            let w = cal.weighted_scale() / scale;
            // Trust above the gate still holds the weight for the first misses.
            assert!(w >= 0.5 * last - 1e-12, "{last} -> {w}");
            fell |= w < last;
            last = w;
        }
        assert!(fell && last < 0.01, "{last}");
        cal.reset();
        assert_eq!(cal.eased, 0.0);
    }

    #[test]
    fn telemetry_never_claims_calibration_when_blocked_or_failed() {
        let stats = |state| OverlayStats {
            state, with_fg: true, gpu_us: 0, age_ms: 0.0, warp_deg: 0.0,
        };
        for state in [
            WarpState::MissingDll, WarpState::NgxFailed, WarpState::BlockedByFg, WarpState::FieldRefused,
            WarpState::Stretched, WarpState::Ready, WarpState::Active,
        ] {
            let text = stats(state).status();
            assert!(!text.contains("calibrating"), "{state:?}: {text}");
            assert!(!text.is_empty(), "{state:?}");
        }
        assert!(stats(WarpState::CalibratingMouse).status().contains("calibrating mouse"));
        assert!(stats(WarpState::MissingDll).status().contains("nvngx_latewarp.dll"));
        assert!(stats(WarpState::NgxFailed).status().contains("NGX feature 15 failed"));
        assert!(stats(WarpState::BlockedByFg).status().contains("FSR/XeSS"));
        let env_off = OverlayStats { with_fg: false, ..stats(WarpState::BlockedByFg) };
        assert!(env_off.status().contains("LARP_FRAME_WARP_WITH_FG=0"));
        let ready_after_warp = OverlayStats { gpu_us: 120, age_ms: 9.5, warp_deg: 0.4, ..stats(WarpState::Ready) };
        assert!(ready_after_warp.status().contains("ready"));
        let warped = OverlayStats { state: WarpState::Active, ..ready_after_warp };
        assert!(warped.status().contains("120 us GPU"));
        // The F10 status row is 74 columns wide.
        let widest = OverlayStats { gpu_us: 50_000, age_ms: 100.0, warp_deg: 15.0, ..warped };
        for s in (0..8).map(|v| OverlayStats { state: WarpState::from_u8(v), ..widest }).chain([env_off]) {
            assert!(s.status().chars().count() <= 74, "{}", s.status());
        }
        for v in 0..=8 {
            let state = WarpState::from_u8(v);
            assert_eq!(state as u8, if v == 8 { 0 } else { v });
            assert_eq!(state.working(), matches!(state, WarpState::Ready | WarpState::Active));
        }
    }

    #[test]
    fn notes_are_ignored_while_off_and_a_resize_clears_only_a_refused_field() {
        // MODE is process-wide and stays off in unit tests: notes are dropped.
        assert!(!active());
        note(WarpState::Stretched);
        assert_ne!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Stretched);
        STATE.store(WarpState::Stretched as u8, Ordering::Relaxed);
        clear_field_refused();
        assert_eq!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Stretched);
        STATE.store(WarpState::FieldRefused as u8, Ordering::Relaxed);
        clear_field_refused();
        assert_eq!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Ready);
        assert!(overlay_stats().is_none() && status().is_empty());
    }

    pub(super) fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.7777778, 0.0, 0.0],
                [0.0, 0.0, 0.0001, -1.0],
                [0.0, 0.0, 0.1, 0.0],
            ],
            from_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5625, 0.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1.0, 0.001],
            ],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 {
            base
        } else {
            build_target_view(&base, yaw_right, pitch_up)
        }
    }

    #[test]
    fn mode_parser_handles_reflex2_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("0"), Some(Mode::Off));
        assert_eq!(Mode::parse("default"), Some(Mode::Off));
        assert_eq!(Mode::parse("on"), Some(Mode::On));
        assert_eq!(Mode::parse("1"), Some(Mode::On));
        assert_eq!(Mode::parse("auto"), Some(Mode::On));
        assert_eq!(Mode::parse("nvidia"), Some(Mode::On));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
    }

    #[test]
    fn axis_calibrator_learns_scale_and_gates_trust() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        assert!(!cal.is_trusted());
        let true_scale = 0.0018_f64;
        for _ in 0..20 {
            cal.measure(20.0, 20.0 * true_scale);
        }
        assert!(cal.is_trusted());
        assert!((cal.per_unit() - true_scale).abs() < 1e-6);

        // Sudden unpredicted camera jump (cutscene / smoothing mismatch) cuts trust.
        for _ in 0..5 {
            cal.measure(20.0, 20.0 * true_scale * 2.5);
        }
        assert!(!cal.is_trusted());
    }

    #[test]
    fn target_view_rotation_matches_observed_delta() {
        let v0 = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let v1 = build_target_view(&v0, 0.03, 0.015);
        let (dyaw, dpitch, pos_jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5, "dyaw={dyaw}");
        assert!((dpitch - 0.015).abs() < 1e-5, "dpitch={dpitch}");
        assert!(pos_jump < 1e-9);
    }

    #[test]
    fn diagonal_turn_respects_radial_limit() {
        let limit = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], limit);
        assert!(x.hypot(y) < limit && x.hypot(y) > 0.95 * limit);
        assert!((x + 2.0 * y).abs() < 1e-10);
        assert_eq!(radial_clamp([f64::NAN, 0.0], limit), [0.0; 2]);
    }

    #[test]
    fn orbit_preserves_pivot_and_rejects_unrelated_translation() {
        let mut v = test_view([15.0, 10.0, 2.0], 0.0, 0.0);
        let mut orbit = Orbit::default();
        for _ in 0..12 {
            let next = orbit_view(&v, 0.01, 0.003, 3.0);
            for i in 0..3 {
                let pivot = |v: &View| v.to_world[3][i] - 3.0 * v.to_world[2][i];
                assert!((pivot(&v) - pivot(&next)).abs() < 1e-9);
                assert!((dot3(axis(&next, 3), axis(&next, i)) + next.from_world[3][i]).abs() < 1e-9);
            }
            orbit.observe(&v, &next, true);
            v = next;
        }
        assert!((orbit.effective() - 3.0).abs() < 1e-8);
        let mut bad = orbit_view(&v, 0.01, 0.0, 0.0);
        bad.to_world[3][2] += 0.5;
        for _ in 0..3 { orbit.observe(&v, &bad, true); }
        assert_eq!(orbit.effective(), 0.0);
        let far = orbit_view(&v, 0.2, 0.1, 5.5);
        assert!(observed_camera_delta(&v, &far).2 <= 0.050001);
    }

    #[test]
    fn steep_pitch_and_yaw_wrap_use_world_z() {
        let v = test_view([0.0; 3], 3.13, -1.16);
        let next = build_target_view(&v, 0.04, -0.01);
        let (yaw, pitch, _) = observed_camera_delta(&v, &next);
        assert!((yaw - 0.04).abs() < 1e-8 && (pitch + 0.01).abs() < 1e-8);
    }

    #[test]
    fn delayed_input_never_rewinds_past_the_consumed_packet() {
        let mut t = PoseTracker::new(CameraTuning::parse(None, None));
        t.push_mouse(10, 3, 5);
        t.consume_mouse(11);
        let base = t.consumed;
        t.push_mouse(12, 10, 20);
        t.push_mouse(13, 20, 30);
        assert_eq!(t.live_mouse_at(5, base), (3, 5));
        assert_eq!(t.live_mouse_at(12, base), (10, 20));
        assert_eq!(t.live_mouse_at(14, base), (20, 30));
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (3, 5));
    }

    #[test]
    fn missed_present_discards_prediction_even_within_the_camera_time_limit() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        tracker.correction = [0.01, -0.02];
        tracker.latest = Some((v, c));
        tracker.cam_rate = [0.4, -0.1];
        tracker.cam_rate_ns = c.frame_ns;
        tracker.stick_mean = [0.5, 0.2];
        tracker.frame_s = 0.02;
        tracker.span = 0.008;
        tracker.missed_present();
        assert!(tracker.prev_view.is_none() && tracker.prev_consumed.is_none() && tracker.latest.is_none());
        assert_eq!(tracker.correction, [0.0; 2]);
        assert_eq!((tracker.cam_rate, tracker.cam_rate_ns), ([0.0; 2], 0));
        assert_eq!((tracker.stick_mean, tracker.frame_s, tracker.span), ([0.0; 2], 0.0, 0.0));
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_x: 10, ..c };
        let p = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, c2.frame_ns, 0, false);
        assert_eq!(p.observed, [0.0; 2]);
        assert_eq!(p.turn, [0.0; 2]);
        assert_eq!(tracker.prev_consumed.unwrap().frame_ns, c2.frame_ns);
    }

    #[test]
    fn newer_view_consumes_its_input_once_and_cuts_clear_prediction() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, mouse_ts: 9_000_000,
            scale: [0.001, -0.001], ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_ts: 29_000_000, mouse_x: 10, ..c };
        let c3 = ConsumedInput { frame_ns: 50_000_000, mouse_ts: 49_000_000, mouse_x: 20, ..c };
        tracker.latest = Some((build_target_view(&v, 0.02, 0.0), c3));
        tracker.push_mouse(48_000_000, 20, 0);
        let pred = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, 51_000_000, 0, false);
        assert!(pred.newer && (pred.raw[0] - 0.01).abs() < 1e-8);
        assert!(pred.turn[0] > 0.0 && pred.radius == 0.0);
        assert_eq!(tracker.predict(&v, c3, 52_000_000, 0, true).turn, [0.0; 2]);
    }

    #[test]
    fn confidence_and_zoom_recalibrate_without_an_on_off_threshold() {
        let mut a = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        a.observe_mouse(10.0, 0.01, 0.001, 0.0);
        assert!(a.weighted_scale() > 0.0 && a.weighted_scale() < 0.001);
        a.observe_mouse(10.0, -0.005, -0.0005, 0.001);
        assert!(a.weighted_scale() < 0.0 && a.weighted_scale() > -0.0005);
    }

    #[test]
    fn soft_clamp_stays_below_gather_threshold() {
        let lim = 1.9_f64.to_radians();
        assert!((soft_clamp(0.01, lim) - 0.01).abs() < 1e-9);
        assert!(soft_clamp(0.5, lim) < lim);
        assert!(soft_clamp(-0.5, lim) > -lim);
    }
}
