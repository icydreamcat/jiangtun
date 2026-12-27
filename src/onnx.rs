//! Dynamic ONNX Runtime C API v17 inference backend (`jiangtun-onnx-v1`).
//!
//! Loads `onnxruntime.dll` (Windows) / `libonnxruntime.so` (Unix) at runtime
//! via [`libloading::Library`] using the frozen `ORT_API_VERSION = 17` vtable,
//! avoiding any link-time dependency on ONNX Runtime headers or binaries.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;

use libloading::{Library, Symbol};

use crate::{
    PERCEPTION_SCHEMA_VERSION, PerceptionError, PerceptionInput, PerceptionPort,
    PerceptionSnapshot, RegionObservation, Result, TemporalHorizons, WorkingGrid,
    build_scanpath_and_transitions, clipped_norm_bbox, compute_color_feeling,
    compute_hierarchy_feeling, compute_mountain_alignment, crowded_regions_from_regions,
    grid_bounds, is_full_canvas_background_layer, make_region, pct_u8, quiet_zones_from_map,
    round4,
};

const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_LEVEL_WARNING: c_int = 2;
const ORT_ENABLE_ALL: c_int = 3;
const ORT_ARENA_ALLOCATOR: c_int = 0;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;

const LEGACY_INPUT_SIZE: usize = 256;
const V2_INPUT_SIZE: usize = 384;
const LETTERBOX_PAD_VALUE: f32 = 20.0 / 255.0;
const INPUT_CHANNELS: usize = 3;
const SAL_GRID: usize = 32;
const DRIVER_CHANNELS: usize = 4;
const HORIZON_CHANNELS: usize = 3;
const DENS_DIM: usize = 2;
const DRIVERS: [&str; 4] = ["L", "C", "K", "M"];

// Verified `struct OrtApi` slot indices from official ONNX Runtime v1.17.3
// `onnxruntime_c_api.h` (binary-compatible with 1.17-1.32+).
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_SESSION_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_NUM_THREADS: usize = 24;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;

#[repr(C)]
struct OrtApi {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtEnv {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtStatus {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtMemoryInfo {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtSession {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtValue {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtSessionOptions {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtRunOptions {
    _private: [u8; 0],
}

#[repr(C)]
struct OrtApiBase {
    get_api: Option<unsafe extern "system" fn(u32) -> *const OrtApi>,
    _get_version_string: Option<unsafe extern "system" fn() -> *const c_char>,
}

#[cfg(windows)]
type OrtChar = u16;
#[cfg(not(windows))]
type OrtChar = c_char;

type GetApiBaseFn = unsafe extern "system" fn() -> *const OrtApiBase;
type GetErrorMessageFn = unsafe extern "system" fn(*const OrtStatus) -> *const c_char;
type CreateEnvFn =
    unsafe extern "system" fn(c_int, *const c_char, *mut *mut OrtEnv) -> *mut OrtStatus;
type CreateSessionFn = unsafe extern "system" fn(
    *const OrtEnv,
    *const OrtChar,
    *const OrtSessionOptions,
    *mut *mut OrtSession,
) -> *mut OrtStatus;
type RunFn = unsafe extern "system" fn(
    *mut OrtSession,
    *const OrtRunOptions,
    *const *const c_char,
    *const *const OrtValue,
    usize,
    *const *const c_char,
    usize,
    *mut *mut OrtValue,
) -> *mut OrtStatus;
type CreateSessionOptionsFn = unsafe extern "system" fn(*mut *mut OrtSessionOptions) -> *mut OrtStatus;
type SetSessionGraphOptLevelFn =
    unsafe extern "system" fn(*mut OrtSessionOptions, c_int) -> *mut OrtStatus;
type SetIntraOpNumThreadsFn =
    unsafe extern "system" fn(*mut OrtSessionOptions, c_int) -> *mut OrtStatus;
type CreateTensorWithDataFn = unsafe extern "system" fn(
    *const OrtMemoryInfo,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut OrtValue,
) -> *mut OrtStatus;
type GetTensorMutableDataFn =
    unsafe extern "system" fn(*mut OrtValue, *mut *mut c_void) -> *mut OrtStatus;
type CreateCpuMemoryInfoFn =
    unsafe extern "system" fn(c_int, c_int, *mut *mut OrtMemoryInfo) -> *mut OrtStatus;
type ReleaseEnvFn = unsafe extern "system" fn(*mut OrtEnv);
type ReleaseStatusFn = unsafe extern "system" fn(*mut OrtStatus);
type ReleaseMemoryInfoFn = unsafe extern "system" fn(*mut OrtMemoryInfo);
type ReleaseSessionFn = unsafe extern "system" fn(*mut OrtSession);
type ReleaseValueFn = unsafe extern "system" fn(*mut OrtValue);
type ReleaseSessionOptionsFn = unsafe extern "system" fn(*mut OrtSessionOptions);

struct OrtFns {
    get_error_message: GetErrorMessageFn,
    create_env: CreateEnvFn,
    create_session: CreateSessionFn,
    run: RunFn,
    create_session_options: CreateSessionOptionsFn,
    set_session_graph_opt_level: SetSessionGraphOptLevelFn,
    set_intra_op_num_threads: SetIntraOpNumThreadsFn,
    create_tensor_with_data: CreateTensorWithDataFn,
    get_tensor_mutable_data: GetTensorMutableDataFn,
    create_cpu_memory_info: CreateCpuMemoryInfoFn,
    release_env: ReleaseEnvFn,
    release_status: ReleaseStatusFn,
    release_memory_info: ReleaseMemoryInfoFn,
    release_session: ReleaseSessionFn,
    release_value: ReleaseValueFn,
    release_session_options: ReleaseSessionOptionsFn,
}

/// Read one function pointer from the `OrtApi` vtable by verified slot index.
unsafe fn load_fn<T: Copy>(api: *const OrtApi, index: usize) -> Result<T> {
    let slot = unsafe { *api.cast::<*const c_void>().add(index) };
    if slot.is_null() {
        return Err(PerceptionError(format!(
            "onnxruntime OrtApi v{ORT_API_VERSION} slot {index} is null"
        )));
    }
    Ok(unsafe { std::mem::transmute_copy(&slot) })
}

impl OrtFns {
    unsafe fn from_api(api: *const OrtApi) -> Result<Self> {
        Ok(Self {
            get_error_message: unsafe { load_fn(api, IDX_GET_ERROR_MESSAGE)? },
            create_env: unsafe { load_fn(api, IDX_CREATE_ENV)? },
            create_session: unsafe { load_fn(api, IDX_CREATE_SESSION)? },
            run: unsafe { load_fn(api, IDX_RUN)? },
            create_session_options: unsafe { load_fn(api, IDX_CREATE_SESSION_OPTIONS)? },
            set_session_graph_opt_level: unsafe { load_fn(api, IDX_SET_SESSION_GRAPH_OPT_LEVEL)? },
            set_intra_op_num_threads: unsafe { load_fn(api, IDX_SET_INTRA_OP_NUM_THREADS)? },
            create_tensor_with_data: unsafe { load_fn(api, IDX_CREATE_TENSOR_WITH_DATA)? },
            get_tensor_mutable_data: unsafe { load_fn(api, IDX_GET_TENSOR_MUTABLE_DATA)? },
            create_cpu_memory_info: unsafe { load_fn(api, IDX_CREATE_CPU_MEMORY_INFO)? },
            release_env: unsafe { load_fn(api, IDX_RELEASE_ENV)? },
            release_status: unsafe { load_fn(api, IDX_RELEASE_STATUS)? },
            release_memory_info: unsafe { load_fn(api, IDX_RELEASE_MEMORY_INFO)? },
            release_session: unsafe { load_fn(api, IDX_RELEASE_SESSION)? },
            release_value: unsafe { load_fn(api, IDX_RELEASE_VALUE)? },
            release_session_options: unsafe { load_fn(api, IDX_RELEASE_SESSION_OPTIONS)? },
        })
    }

    unsafe fn check_status(&self, status: *mut OrtStatus, ctx: &str) -> Result<()> {
        if status.is_null() {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.get_error_message)(status);
            let text = if ptr.is_null() {
                "unknown onnxruntime error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            };
            (self.release_status)(status);
            text
        };
        Err(PerceptionError(format!("onnxruntime {ctx}: {msg}")))
    }
}

struct OrtSessionInner {
    fns: OrtFns,
    env: *mut OrtEnv,
    mem_info: *mut OrtMemoryInfo,
    options: *mut OrtSessionOptions,
    session: *mut OrtSession,
    // Kept last so the dynamic library stays mapped until all Release* calls finish.
    _lib: Library,
}

// Safety: `OrtSessionInner` is only ever accessed through a `Mutex` in
// `OnnxPerceptionBackend`; ONNX Runtime sessions support running from any thread
// when serialized.
unsafe impl Send for OrtSessionInner {}

impl Drop for OrtSessionInner {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                (self.fns.release_session)(self.session);
                self.session = ptr::null_mut();
            }
            if !self.options.is_null() {
                (self.fns.release_session_options)(self.options);
                self.options = ptr::null_mut();
            }
            if !self.mem_info.is_null() {
                (self.fns.release_memory_info)(self.mem_info);
                self.mem_info = ptr::null_mut();
            }
            if !self.env.is_null() {
                (self.fns.release_env)(self.env);
                self.env = ptr::null_mut();
            }
        }
    }
}

/// ONNX Runtime perception backend (`jiangtun-onnx-v1`).
pub struct OnnxPerceptionBackend {
    inner: Mutex<OrtSessionInner>,
    input_size: usize,
    use_letterbox: bool,
    has_horizons: bool,
}

#[cfg(windows)]
fn path_to_ort_chars(path: &Path) -> Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(PerceptionError(
            "model path contains interior NUL byte".to_string(),
        ));
    }
    wide.push(0);
    Ok(wide)
}

#[cfg(not(windows))]
fn path_to_ort_chars(path: &Path) -> Result<Vec<c_char>> {
    let s = path
        .to_str()
        .ok_or_else(|| PerceptionError("model path is not valid UTF-8".to_string()))?;
    let cstr = CString::new(s)
        .map_err(|_| PerceptionError("model path contains interior NUL byte".to_string()))?;
    Ok(cstr.into_bytes_with_nul().into_iter().map(|b| b as c_char).collect())
}

impl OnnxPerceptionBackend {
    /// Load ONNX Runtime from `dll_path` and initialize a CPU session for `model_path`.
    pub fn load(dll_path: &Path, model_path: &Path) -> Result<Self> {
        if !model_path.is_file() {
            return Err(PerceptionError(format!(
                "onnx model file not found: {}",
                model_path.display()
            )));
        }

        let lib = unsafe { Library::new(dll_path) }.map_err(|err| {
            PerceptionError(format!(
                "failed to load onnxruntime library {}: {err}",
                dll_path.display()
            ))
        })?;

        let api_ptr = unsafe {
            let get_api_base: Symbol<'_, GetApiBaseFn> =
                lib.get(b"OrtGetApiBase\0").map_err(|err| {
                    PerceptionError(format!("missing OrtGetApiBase symbol: {err}"))
                })?;
            let base = get_api_base();
            if base.is_null() {
                return Err(PerceptionError("OrtGetApiBase returned null".to_string()));
            }
            let get_api = (*base)
                .get_api
                .ok_or_else(|| PerceptionError("OrtApiBase::GetApi is null".to_string()))?;
            let api = get_api(ORT_API_VERSION);
            if api.is_null() {
                return Err(PerceptionError(format!(
                    "OrtApiBase::GetApi({ORT_API_VERSION}) returned null"
                )));
            }
            api
        };

        let fns = unsafe { OrtFns::from_api(api_ptr)? };

        let mut inner = OrtSessionInner {
            fns,
            env: ptr::null_mut(),
            mem_info: ptr::null_mut(),
            options: ptr::null_mut(),
            session: ptr::null_mut(),
            _lib: lib,
        };

        let log_id = CString::new("jiangtun").expect("static string without NUL");
        unsafe {
            let st = (inner.fns.create_env)(
                ORT_LOGGING_LEVEL_WARNING,
                log_id.as_ptr(),
                &mut inner.env,
            );
            inner.fns.check_status(st, "CreateEnv")?;

            let st = (inner.fns.create_cpu_memory_info)(
                ORT_ARENA_ALLOCATOR,
                ORT_MEM_TYPE_DEFAULT,
                &mut inner.mem_info,
            );
            inner.fns.check_status(st, "CreateCpuMemoryInfo")?;

            let st = (inner.fns.create_session_options)(&mut inner.options);
            inner.fns.check_status(st, "CreateSessionOptions")?;

            let st = (inner.fns.set_intra_op_num_threads)(inner.options, 4);
            inner.fns.check_status(st, "SetIntraOpNumThreads")?;

            let st = (inner.fns.set_session_graph_opt_level)(inner.options, ORT_ENABLE_ALL);
            inner
                .fns
                .check_status(st, "SetSessionGraphOptimizationLevel")?;

            let model_ort_path = path_to_ort_chars(model_path)?;
            let st = (inner.fns.create_session)(
                inner.env,
                model_ort_path.as_ptr(),
                inner.options,
                &mut inner.session,
            );
            inner.fns.check_status(st, "CreateSession")?;
        }

        // Auto-probe input spatial size & optional `sal_horizons` output once at load time:
        // 1) 384x384 letterbox + 4 outputs (`sal_horizons`, v8_pro/v9_apex/v10_wild)
        // 2) 384x384 letterbox + 3 outputs
        // 3) 256x256 legacy + 3 outputs (v1-v7)
        let mut backend = Self {
            inner: Mutex::new(inner),
            input_size: V2_INPUT_SIZE,
            use_letterbox: true,
            has_horizons: true,
        };
        let mut probe_384 = vec![0.0f32; INPUT_CHANNELS * V2_INPUT_SIZE * V2_INPUT_SIZE];
        if backend.run_inference(&mut probe_384).is_err() {
            backend.has_horizons = false;
            if backend.run_inference(&mut probe_384).is_err() {
                backend.input_size = LEGACY_INPUT_SIZE;
                backend.use_letterbox = false;
            }
        }
        Ok(backend)
    }

    /// Discover the ONNX model and runtime library from env vars or workspace paths.
    ///
    /// Returns `None` cleanly if either asset is missing or fails to load.
    pub fn discover(workspace: Option<&Path>) -> Option<Self> {
        let model_path = find_model_path(workspace)?;
        let dll_candidates = find_dll_candidates(workspace, &model_path);
        for dll_path in dll_candidates {
            if let Ok(backend) = Self::load(&dll_path, &model_path) {
                return Some(backend);
            }
        }
        None
    }

    fn run_inference(
        &self,
        rgb_nchw: &mut [f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PerceptionError("onnxruntime session mutex poisoned".to_string()))?;

        let input_shape: [i64; 4] = [
            1,
            INPUT_CHANNELS as i64,
            self.input_size as i64,
            self.input_size as i64,
        ];
        let input_bytes = std::mem::size_of_val(rgb_nchw);

        let mut input_tensor: *mut OrtValue = ptr::null_mut();
        let mut outputs: [*mut OrtValue; 4] = [ptr::null_mut(); 4];

        let input_name = CString::new("rgb").expect("static string");
        let out_sal_name = CString::new("sal_probs").expect("static string");
        let out_drv_name = CString::new("driver_maps").expect("static string");
        let out_dens_name = CString::new("dens_pred").expect("static string");
        let out_hor_name = CString::new("sal_horizons").expect("static string");

        let input_names = [input_name.as_ptr()];
        let output_names_all = [
            out_sal_name.as_ptr(),
            out_drv_name.as_ptr(),
            out_dens_name.as_ptr(),
            out_hor_name.as_ptr(),
        ];
        let out_count = if self.has_horizons { 4 } else { 3 };

        let result = (|| unsafe {
            let st = (inner.fns.create_tensor_with_data)(
                inner.mem_info,
                rgb_nchw.as_mut_ptr().cast::<c_void>(),
                input_bytes,
                input_shape.as_ptr(),
                input_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut input_tensor,
            );
            inner
                .fns
                .check_status(st, "CreateTensorWithDataAsOrtValue")?;

            let inputs = [input_tensor as *const OrtValue];
            let st = (inner.fns.run)(
                inner.session,
                ptr::null(),
                input_names.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                output_names_all.as_ptr(),
                out_count,
                outputs.as_mut_ptr(),
            );
            inner.fns.check_status(st, "Run")?;

            let sal_len = SAL_GRID * SAL_GRID;
            let drv_len = DRIVER_CHANNELS * SAL_GRID * SAL_GRID;
            let sal_probs = copy_output_f32(&inner.fns, outputs[0], sal_len, "sal_probs")?;
            let driver_maps = copy_output_f32(&inner.fns, outputs[1], drv_len, "driver_maps")?;
            let dens_pred = copy_output_f32(&inner.fns, outputs[2], DENS_DIM, "dens_pred")?;
            let sal_horizons = if self.has_horizons {
                let hor_len = HORIZON_CHANNELS * SAL_GRID * SAL_GRID;
                Some(copy_output_f32(&inner.fns, outputs[3], hor_len, "sal_horizons")?)
            } else {
                None
            };
            Ok((sal_probs, driver_maps, dens_pred, sal_horizons))
        })();

        unsafe {
            if !input_tensor.is_null() {
                (inner.fns.release_value)(input_tensor);
            }
            for out in &mut outputs {
                if !out.is_null() {
                    (inner.fns.release_value)(*out);
                    *out = ptr::null_mut();
                }
            }
        }

        result
    }
}

unsafe fn copy_output_f32(
    fns: &OrtFns,
    value: *mut OrtValue,
    expected_len: usize,
    name: &str,
) -> Result<Vec<f32>> {
    if value.is_null() {
        return Err(PerceptionError(format!(
            "onnxruntime output tensor \"{name}\" is null"
        )));
    }
    let mut raw: *mut c_void = ptr::null_mut();
    let st = unsafe { (fns.get_tensor_mutable_data)(value, &mut raw) };
    unsafe { fns.check_status(st, "GetTensorMutableData")? };
    if raw.is_null() {
        return Err(PerceptionError(format!(
            "onnxruntime output tensor \"{name}\" data pointer is null"
        )));
    }
    let slice = unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), expected_len) };
    Ok(slice.to_vec())
}

fn find_model_path(workspace: Option<&Path>) -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("UDE_JIANGTUN_ONNX") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(ws) = workspace {
        let p1 = ws.join("models").join("jiangtun").join("jiangtun-v1.onnx");
        if p1.is_file() {
            return Some(p1);
        }
        if let Some(parent) = ws.parent() {
            let p2 = parent
                .join("models")
                .join("jiangtun")
                .join("jiangtun-v1.onnx");
            if p2.is_file() {
                return Some(p2);
            }
        }
    }
    None
}

fn find_dll_candidates(workspace: Option<&Path>, model_path: &Path) -> Vec<PathBuf> {
    #[cfg(windows)]
    const LIB_NAME: &str = "onnxruntime.dll";
    #[cfg(not(windows))]
    const LIB_NAME: &str = "libonnxruntime.so";

    let mut out = Vec::new();
    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if !p.as_os_str().is_empty() {
            out.push(p);
        }
    }
    if let Some(ws) = workspace {
        let p = ws.join("tools").join("bin").join(LIB_NAME);
        if p.is_file() {
            out.push(p);
        }
    }
    if let Some(model_dir) = model_path.parent() {
        let p = model_dir.join(LIB_NAME);
        if p.is_file() {
            out.push(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let p = exe_dir.join(LIB_NAME);
        if p.is_file() {
            out.push(p);
        }
    }
    out.push(PathBuf::from(LIB_NAME));
    out
}

/// Bilinearly resample `rgba` (`width x height`) to `target_size x target_size` RGB NCHW `f32`.
fn resample_rgba_to_nchw_f32(rgba: &[u8], width: u32, height: u32, target_size: usize) -> Result<Vec<f32>> {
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

    let sw = width as usize;
    let sh = height as usize;
    let plane = target_size * target_size;
    let mut out = vec![0.0f32; INPUT_CHANNELS * plane];

    let sample_px = |x: usize, y: usize| -> [f32; 3] {
        let i = (y * sw + x) * 4;
        let a = rgba[i + 3] as f32 / 255.0;
        [
            (rgba[i] as f32 / 255.0) * a,
            (rgba[i + 1] as f32 / 255.0) * a,
            (rgba[i + 2] as f32 / 255.0) * a,
        ]
    };

    for dy in 0..target_size {
        let fy = if sh == 1 {
            0.0
        } else {
            ((dy as f32 + 0.5) * sh as f32 / target_size as f32 - 0.5).clamp(0.0, (sh - 1) as f32)
        };
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;

        for dx in 0..target_size {
            let fx = if sw == 1 {
                0.0
            } else {
                ((dx as f32 + 0.5) * sw as f32 / target_size as f32 - 0.5)
                    .clamp(0.0, (sw - 1) as f32)
            };
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;

            let p00 = sample_px(x0, y0);
            let p10 = sample_px(x1, y0);
            let p01 = sample_px(x0, y1);
            let p11 = sample_px(x1, y1);

            let dst = dy * target_size + dx;
            for c in 0..3 {
                let top = p00[c] * (1.0 - wx) + p10[c] * wx;
                let bot = p01[c] * (1.0 - wx) + p11[c] * wx;
                out[c * plane + dst] = (top * (1.0 - wy) + bot * wy).clamp(0.0, 1.0);
            }
        }
    }

    Ok(out)
}

/// Aspect-preserving letterbox resample into `target_size x target_size` RGB NCHW `f32`.
/// Returns `(rgb_nchw, [ox_norm, oy_norm, nw_norm, nh_norm])`.
fn resample_rgba_letterbox_to_nchw_f32(
    rgba: &[u8],
    width: u32,
    height: u32,
    target_size: usize,
) -> Result<(Vec<f32>, [f32; 4])> {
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

    let sw = width as usize;
    let sh = height as usize;
    let scale = (target_size as f32 / sw as f32).min(target_size as f32 / sh as f32);
    let nw = ((sw as f32 * scale).round() as usize).clamp(1, target_size);
    let nh = ((sh as f32 * scale).round() as usize).clamp(1, target_size);
    let ox = (target_size - nw) / 2;
    let oy = (target_size - nh) / 2;

    let plane = target_size * target_size;
    let mut out = vec![LETTERBOX_PAD_VALUE; INPUT_CHANNELS * plane];

    let sample_px = |x: usize, y: usize| -> [f32; 3] {
        let i = (y * sw + x) * 4;
        let a = rgba[i + 3] as f32 / 255.0;
        [
            (rgba[i] as f32 / 255.0) * a,
            (rgba[i + 1] as f32 / 255.0) * a,
            (rgba[i + 2] as f32 / 255.0) * a,
        ]
    };

    for ry in 0..nh {
        let fy = if sh == 1 {
            0.0
        } else {
            ((ry as f32 + 0.5) * sh as f32 / nh as f32 - 0.5).clamp(0.0, (sh - 1) as f32)
        };
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;

        for rx in 0..nw {
            let fx = if sw == 1 {
                0.0
            } else {
                ((rx as f32 + 0.5) * sw as f32 / nw as f32 - 0.5).clamp(0.0, (sw - 1) as f32)
            };
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;

            let p00 = sample_px(x0, y0);
            let p10 = sample_px(x1, y0);
            let p01 = sample_px(x0, y1);
            let p11 = sample_px(x1, y1);

            let dst = (oy + ry) * target_size + (ox + rx);
            for c in 0..3 {
                let top = p00[c] * (1.0 - wx) + p10[c] * wx;
                let bot = p01[c] * (1.0 - wx) + p11[c] * wx;
                out[c * plane + dst] = (top * (1.0 - wy) + bot * wy).clamp(0.0, 1.0);
            }
        }
    }

    let inv = 1.0 / target_size as f32;
    Ok((out, [ox as f32 * inv, oy as f32 * inv, nw as f32 * inv, nh as f32 * inv]))
}

fn map_bbox_to_letterbox(bbox: [f32; 4], active: [f32; 4]) -> [f32; 4] {
    [
        (active[0] + bbox[0] * active[2]).clamp(0.0, 1.0),
        (active[1] + bbox[1] * active[3]).clamp(0.0, 1.0),
        (bbox[2] * active[2]).clamp(0.0, 1.0),
        (bbox[3] * active[3]).clamp(0.0, 1.0),
    ]
}

/// Compute local visual clutter/edge density inside `bbox` from `WorkingGrid`
/// so clean high-contrast headlines are not falsely flagged with `!CLUT`.
fn region_edge_clutter_density(grid: &WorkingGrid, bbox: [f32; 4]) -> f32 {
    let (x0, y0, x1, y1) = grid_bounds(bbox, grid.w, grid.h);
    let mut sum_grad = 0.0f32;
    let mut high_cnt = 0.0f32;
    let mut count = 0.0f32;

    for y in y0..y1 {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(grid.h - 1);
        for x in x0..x1 {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(grid.w - 1);
            let gx = (grid.lum[y * grid.w + xp] - grid.lum[y * grid.w + xm]).abs();
            let gy = (grid.lum[yp * grid.w + x] - grid.lum[ym * grid.w + x]).abs();
            let g = (gx * gx + gy * gy).sqrt();
            sum_grad += g;
            if g > 0.22 {
                high_cnt += 1.0;
            }
            count += 1.0;
        }
    }
    if count <= 0.0 {
        return 0.0;
    }
    (0.55 * (sum_grad / count * 2.4) + 0.45 * (high_cnt / count * 1.8)).clamp(0.0, 1.0)
}

fn pool_onnx_region(
    bbox: [f32; 4],
    sal_probs: &[f32],
    driver_maps: &[f32],
    max_sal_global: f32,
) -> (f32, f32, f32, &'static str) {
    let (x0, y0, x1, y1) = grid_bounds(bbox, SAL_GRID, SAL_GRID);
    let plane = SAL_GRID * SAL_GRID;

    let mut sum_sal = 0.0f32;
    let mut sum_sal_sq = 0.0f32;
    let mut drv_sums = [0.0f32; DRIVER_CHANNELS];
    let mut count = 0.0f32;

    for y in y0..y1 {
        let row = y * SAL_GRID;
        for x in x0..x1 {
            let idx = row + x;
            let s = sal_probs[idx];
            sum_sal += s;
            sum_sal_sq += s * s;
            for (c, drv_sum) in drv_sums.iter_mut().enumerate() {
                *drv_sum += driver_maps[c * plane + idx];
            }
            count += 1.0;
        }
    }

    if count <= 0.0 {
        return (0.0, 0.0, 0.0, "L");
    }

    let mean_sal = sum_sal / count;
    let variance = (sum_sal_sq / count - mean_sal * mean_sal).max(0.0);
    // Matches `pool_region_scores` in the trainer: blend mean intensity and integrated mass.
    let raw_weight = (0.5 * mean_sal + 0.5 * sum_sal).max(0.0);
    let density = if max_sal_global > 1e-6 {
        (mean_sal / max_sal_global).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut best_ch = 0usize;
    let mut best_val = drv_sums[0];
    for (c, &val) in drv_sums.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_ch = c;
        }
    }

    (raw_weight, variance, density, DRIVERS[best_ch])
}

fn pool_horizon_rankings(
    layer_boxes: &[(String, [f32; 4])],
    sal_horizons: &[f32],
) -> TemporalHorizons {
    let plane = SAL_GRID * SAL_GRID;
    let pool_channel = |ch: usize| -> Vec<(String, u8)> {
        let slice = &sal_horizons[ch * plane..(ch + 1) * plane];
        let mut raw: Vec<(String, f32)> = Vec::with_capacity(layer_boxes.len());
        let mut total = 0.0f32;
        for (id, bbox) in layer_boxes {
            let (x0, y0, x1, y1) = grid_bounds(*bbox, SAL_GRID, SAL_GRID);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * SAL_GRID;
                for x in x0..x1 {
                    sum += slice[row + x];
                    cnt += 1.0;
                }
            }
            let w = if cnt > 0.0 {
                (0.5 * (sum / cnt) + 0.5 * sum).max(0.0)
            } else {
                0.0
            };
            total += w;
            raw.push((id.clone(), w));
        }
        let mut scored: Vec<(String, f32, u8)> = raw
            .into_iter()
            .map(|(id, w)| {
                let nw = if total > 1e-6 { w / total } else { 0.0 };
                (id, nw, pct_u8(nw))
            })
            .filter(|(_, _, pct)| *pct > 0)
            .collect();
        scored.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        scored
            .into_iter()
            .take(5)
            .map(|(id, _, pct)| (id, pct))
            .collect()
    };

    TemporalHorizons {
        h1s: pool_channel(0),
        h3s: pool_channel(1),
        h7s: pool_channel(2),
    }
}

impl PerceptionPort for OnnxPerceptionBackend {
    fn backend(&self) -> &'static str {
        "jiangtun-onnx-v1"
    }

    fn observe(&self, input: &PerceptionInput<'_>) -> Result<PerceptionSnapshot> {
        let (mut rgb_nchw, active_box) = if self.use_letterbox {
            resample_rgba_letterbox_to_nchw_f32(input.rgba, input.width, input.height, self.input_size)?
        } else {
            (
                resample_rgba_to_nchw_f32(input.rgba, input.width, input.height, self.input_size)?,
                [0.0, 0.0, 1.0, 1.0],
            )
        };
        let (sal_probs, driver_maps, dens_pred, sal_horizons) =
            self.run_inference(&mut rgb_nchw)?;

        let grid = WorkingGrid::from_rgba(input.rgba, input.width, input.height)?;
        let bg_hex = input.canvas.background.as_str();
        let canvas_w = input.canvas.width as f32;
        let canvas_h = input.canvas.height as f32;
        let max_sal_global = sal_probs.iter().copied().fold(0.0f32, f32::max);

        let total_layers = input.layers.len();
        let mut regions: Vec<RegionObservation> = Vec::new();
        let mut region_pool_boxes: Vec<(String, [f32; 4])> = Vec::new();
        for (idx, layer) in input.layers.iter().enumerate() {
            let Some(bbox) = clipped_norm_bbox(layer, canvas_w, canvas_h) else {
                continue;
            };
            let pool_box = if self.use_letterbox {
                map_bbox_to_letterbox(bbox, active_box)
            } else {
                bbox
            };
            let (raw_weight, variance, _sal_density, driver) =
                pool_onnx_region(pool_box, &sal_probs, &driver_maps, max_sal_global);
            let density = region_edge_clutter_density(&grid, bbox);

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
            region_pool_boxes.push((id.clone(), pool_box));
            regions.push(make_region(
                id,
                &layer.kind,
                bbox,
                raw_weight,
                density,
                "isotropic",
                driver,
            ));
        }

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

        regions.sort_by(|a, b| a.id.cmp(&b.id));

        let (scanpath, transitions) = build_scanpath_and_transitions(&regions);
        let alignment = input
            .mountain
            .map(|m| compute_mountain_alignment(&scanpath, m));
        let info_density_pct = pct_u8(dens_pred[0].clamp(0.0, 1.0));
        let clutter_pct = pct_u8(dens_pred[1].clamp(0.0, 1.0));
        let crowded_regions = crowded_regions_from_regions(&regions);
        let quiet_zones = quiet_zones_from_map(&sal_probs, SAL_GRID, SAL_GRID);
        let color_feel = compute_color_feeling(&grid, bg_hex, &regions);
        let hierarchy_feel = compute_hierarchy_feeling(&regions, &scanpath);
        let horizons = sal_horizons
            .as_deref()
            .map(|h| pool_horizon_rankings(&region_pool_boxes, h));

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
            horizons,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CanvasSpec, LayerBox};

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

    #[test]
    fn onnx_backend_runs_live_when_configured() {
        let (Some(model_env), Some(dll_env)) = (
            std::env::var_os("UDE_JIANGTUN_ONNX"),
            std::env::var_os("ORT_DYLIB_PATH"),
        ) else {
            return;
        };

        let backend = OnnxPerceptionBackend::load(Path::new(&dll_env), Path::new(&model_env))
            .expect("failed to load ONNX perception backend");

        let (w, h) = (256u32, 256u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[0x14, 0x18, 0x1E, 0xFF]);
        }
        // Vivid red chroma pop rect vs BT.709-matched gray neutral peer.
        fill_rect(&mut rgba, w, h, 32, 88, 72, 80, [0xFF, 0x3B, 0x1F]);
        fill_rect(&mut rgba, w, h, 152, 88, 72, 80, [0x6F, 0x6F, 0x6F]);

        let layers = vec![
            LayerBox {
                id: "chroma_pop".to_string(),
                kind: "rect".to_string(),
                x: 32.0,
                y: 88.0,
                w: 72.0,
                h: 80.0,
                fill: Some("#FF3B1F".to_string()),
                is_media: false,
            },
            LayerBox {
                id: "neutral_peer".to_string(),
                kind: "rect".to_string(),
                x: 152.0,
                y: 88.0,
                w: 72.0,
                h: 80.0,
                fill: Some("#6F6F6F".to_string()),
                is_media: false,
            },
        ];

        let snap = backend
            .observe(&PerceptionInput {
                canvas: CanvasSpec {
                    width: w,
                    height: h,
                    background: "#14181E".to_string(),
                },
                layers: &layers,
                doc_revision: 1,
                rgba: &rgba,
                width: w,
                height: h,
                mountain: None,
            })
            .expect("live ONNX observe failed");

        assert_eq!(snap.backend, "jiangtun-onnx-v1");
        assert_eq!(snap.scanpath.first().map(String::as_str), Some("chroma_pop"));
        let chroma = snap
            .regions
            .iter()
            .find(|r| r.id == "chroma_pop")
            .expect("chroma_pop region missing");
        assert_eq!(
            chroma.driver, "C",
            "expected chroma_pop driver C, got {:?} (regions: {:?})",
            chroma.driver, snap.regions
        );
        if backend.has_horizons {
            let h = snap.horizons.as_ref().expect("expected temporal horizons");
            assert!(!h.h1s.is_empty() && !h.h3s.is_empty() && !h.h7s.is_empty(), "{h:?}");
        }
    }
}
