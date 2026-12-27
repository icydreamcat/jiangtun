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
    MotionFeeling, PERCEPTION_SCHEMA_VERSION, PerceptionError, PerceptionInput, PerceptionPort,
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
const FOVEA_PERIPH_SIZE: usize = 160;
const FOVEA_PATCH_SIZE: usize = 192;
const FOVEA_PATCH_GRID: usize = 12;
const FOVEA_PERIPH_DIM: usize = 96;
const FOVEA_RET_DIM: usize = 48;
const FOVEA_CORTEX_DIM: usize = 64;
const FOVEA_CROP_FRAC: f32 = 0.30;
const FOVEA_IOR_STRENGTH: f32 = 0.95;
const FOVEA_REPULSION_SIGMA: f32 = 0.16;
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

struct FoveaSessionsInner {
    fns: OrtFns,
    env: *mut OrtEnv,
    mem_info: *mut OrtMemoryInfo,
    options: *mut OrtSessionOptions,
    periph: *mut OrtSession,
    patch: *mut OrtSession,
    cortex: *mut OrtSession,
    state: FoveaStreamState,
    _lib: Library,
}

unsafe impl Send for FoveaSessionsInner {}

impl Drop for FoveaSessionsInner {
    fn drop(&mut self) {
        unsafe {
            for sess in [&mut self.cortex, &mut self.patch, &mut self.periph] {
                if !sess.is_null() {
                    (self.fns.release_session)(*sess);
                    *sess = ptr::null_mut();
                }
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

struct FoveaStreamState {
    h: Vec<f32>,
    visited: Vec<f32>,
    prev_sal: Vec<f32>,
    prev_luma: Vec<f32>,
    prev_peak_xy: Option<[f32; 2]>,
    prev_doc_revision: u64,
    frame_idx: u64,
}

impl FoveaStreamState {
    fn new() -> Self {
        let plane = SAL_GRID * SAL_GRID;
        Self {
            h: vec![0.0; FOVEA_CORTEX_DIM * plane],
            visited: vec![0.0; plane],
            prev_sal: vec![1.0 / plane as f32; plane],
            prev_luma: vec![0.0; FOVEA_PERIPH_SIZE * FOVEA_PERIPH_SIZE],
            prev_peak_xy: None,
            prev_doc_revision: u64::MAX,
            frame_idx: 0,
        }
    }

    fn reset_memory(&mut self) {
        let plane = SAL_GRID * SAL_GRID;
        self.h.fill(0.0);
        self.visited.fill(0.0);
        self.prev_sal.fill(1.0 / plane as f32);
    }
}

enum BackendKind {
    Single {
        inner: Mutex<OrtSessionInner>,
        input_size: usize,
        use_letterbox: bool,
        has_horizons: bool,
    },
    Fovea {
        inner: Mutex<FoveaSessionsInner>,
    },
}

/// ONNX Runtime perception backend (`jiangtun-onnx-v1`).
///
/// Supports both legacy single-file ONNX models (`v1`–`v10_wild`) and the
/// 3-graph biomimetic foveated streaming engine (`v11_fovea`).
pub struct OnnxPerceptionBackend {
    kind: BackendKind,
}

fn resolve_fovea_triplet(model_path: &Path) -> Option<(PathBuf, PathBuf, PathBuf)> {
    if model_path.is_dir() {
        let p = model_path.join("jiangtun-fovea-periph.onnx");
        let f = model_path.join("jiangtun-fovea-patch.onnx");
        let c = model_path.join("jiangtun-fovea-cortex.onnx");
        if p.is_file() && f.is_file() && c.is_file() {
            return Some((p, f, c));
        }
        return None;
    }
    let name = model_path.file_name()?.to_str()?;
    if name.contains("-periph") {
        let dir = model_path.parent()?;
        let patch = dir.join(name.replace("-periph", "-patch"));
        let cortex = dir.join(name.replace("-periph", "-cortex"));
        if model_path.is_file() && patch.is_file() && cortex.is_file() {
            return Some((model_path.to_path_buf(), patch, cortex));
        }
    }
    None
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
    /// Load ONNX Runtime from `dll_path` and initialize either a single-file
    /// session or a 3-graph biomimetic Fovea streaming engine.
    pub fn load(dll_path: &Path, model_path: &Path) -> Result<Self> {
        let fovea_triplet = resolve_fovea_triplet(model_path);
        if fovea_triplet.is_none() && !model_path.is_file() {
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

        if let Some((periph_p, patch_p, cortex_p)) = fovea_triplet {
            let mut inner = FoveaSessionsInner {
                fns,
                env: ptr::null_mut(),
                mem_info: ptr::null_mut(),
                options: ptr::null_mut(),
                periph: ptr::null_mut(),
                patch: ptr::null_mut(),
                cortex: ptr::null_mut(),
                state: FoveaStreamState::new(),
                _lib: lib,
            };
            let log_id = CString::new("jiangtun-fovea").expect("static string without NUL");
            unsafe {
                inner.fns.check_status(
                    (inner.fns.create_env)(ORT_LOGGING_LEVEL_WARNING, log_id.as_ptr(), &mut inner.env),
                    "CreateEnv",
                )?;
                inner.fns.check_status(
                    (inner.fns.create_cpu_memory_info)(
                        ORT_ARENA_ALLOCATOR,
                        ORT_MEM_TYPE_DEFAULT,
                        &mut inner.mem_info,
                    ),
                    "CreateCpuMemoryInfo",
                )?;
                inner
                    .fns
                    .check_status((inner.fns.create_session_options)(&mut inner.options), "CreateSessionOptions")?;
                inner
                    .fns
                    .check_status((inner.fns.set_intra_op_num_threads)(inner.options, 4), "SetIntraOpNumThreads")?;
                inner.fns.check_status(
                    (inner.fns.set_session_graph_opt_level)(inner.options, ORT_ENABLE_ALL),
                    "SetSessionGraphOptimizationLevel",
                )?;
                for (p, dst) in [
                    (&periph_p, &mut inner.periph),
                    (&patch_p, &mut inner.patch),
                    (&cortex_p, &mut inner.cortex),
                ] {
                    let ort_p = path_to_ort_chars(p)?;
                    inner.fns.check_status(
                        (inner.fns.create_session)(inner.env, ort_p.as_ptr(), inner.options, dst),
                        "CreateSession(fovea)",
                    )?;
                }
            }
            return Ok(Self {
                kind: BackendKind::Fovea {
                    inner: Mutex::new(inner),
                },
            });
        }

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
            kind: BackendKind::Single {
                inner: Mutex::new(inner),
                input_size: V2_INPUT_SIZE,
                use_letterbox: true,
                has_horizons: true,
            },
        };
        let mut probe_384 = vec![0.0f32; INPUT_CHANNELS * V2_INPUT_SIZE * V2_INPUT_SIZE];
        if backend.run_inference(&mut probe_384).is_err() {
            if let BackendKind::Single { has_horizons, .. } = &mut backend.kind {
                *has_horizons = false;
            }
            if backend.run_inference(&mut probe_384).is_err() {
                if let BackendKind::Single {
                    input_size,
                    use_letterbox,
                    ..
                } = &mut backend.kind
                {
                    *input_size = LEGACY_INPUT_SIZE;
                    *use_letterbox = false;
                }
            }
        }
        Ok(backend)
    }

    pub fn has_horizons(&self) -> bool {
        match &self.kind {
            BackendKind::Single { has_horizons, .. } => *has_horizons,
            BackendKind::Fovea { .. } => true,
        }
    }

    pub fn is_fovea(&self) -> bool {
        matches!(self.kind, BackendKind::Fovea { .. })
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
        let BackendKind::Single {
            inner: inner_mutex,
            input_size,
            has_horizons,
            ..
        } = &self.kind
        else {
            return Err(PerceptionError("run_inference called on Fovea backend".to_string()));
        };
        let inner = inner_mutex
            .lock()
            .map_err(|_| PerceptionError("onnxruntime session mutex poisoned".to_string()))?;

        let input_shape: [i64; 4] = [
            1,
            INPUT_CHANNELS as i64,
            *input_size as i64,
            *input_size as i64,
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
        let out_count = if *has_horizons { 4 } else { 3 };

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
            let sal_horizons = if *has_horizons {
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
    let mut max_sal = 0.0f32;
    let mut drv_sums = [0.0f32; DRIVER_CHANNELS];
    let mut count = 0.0f32;

    for y in y0..y1 {
        let row = y * SAL_GRID;
        for x in x0..x1 {
            let idx = row + x;
            let s = sal_probs[idx];
            sum_sal += s;
            sum_sal_sq += s * s;
            if s > max_sal {
                max_sal = s;
            }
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
    // Peak-aware pooling so tight focal titles hit by Hop #1 aren't drowned by huge flat plates.
    let raw_weight = (0.40 * max_sal + 0.35 * mean_sal + 0.25 * sum_sal).max(0.0);
    let density = if max_sal_global > 1e-6 {
        (max_sal / max_sal_global).clamp(0.0, 1.0)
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
            let mut max_s = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * SAL_GRID;
                for x in x0..x1 {
                    let s = slice[row + x];
                    sum += s;
                    if s > max_s {
                        max_s = s;
                    }
                    cnt += 1.0;
                }
            }
            let w = if cnt > 0.0 {
                (0.40 * max_s + 0.35 * (sum / cnt) + 0.25 * sum).max(0.0)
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

fn synthesize_spatial_zone_regions_onnx(
    sal_probs: &[f32],
    driver_maps: &[f32],
    max_sal_global: f32,
    active_box: [f32; 4],
    use_letterbox: bool,
    grid: &WorkingGrid,
    excluded_boxes: &[[f32; 4]],
) -> (Vec<RegionObservation>, Vec<(String, [f32; 4])>) {
    const ZONES: [&str; 9] = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"];
    let mut regions = Vec::new();
    let mut pool_boxes = Vec::new();
    let third = 1.0f32 / 3.0f32;

    for row in 0..3 {
        for col in 0..3 {
            let zi = row * 3 + col;
            let bbox = [col as f32 * third, row as f32 * third, third, third];
            let cx = bbox[0] + bbox[2] * 0.5;
            let cy = bbox[1] + bbox[3] * 0.5;
            if excluded_boxes
                .iter()
                .any(|b| cx >= b[0] && cx <= b[0] + b[2] && cy >= b[1] && cy <= b[1] + b[3])
            {
                continue;
            }
            let pool_box = if use_letterbox {
                map_bbox_to_letterbox(bbox, active_box)
            } else {
                bbox
            };
            let (raw_weight, _variance, _peak_ratio, driver) =
                pool_onnx_region(pool_box, sal_probs, driver_maps, max_sal_global);
            let density = region_edge_clutter_density(grid, bbox);
            let id = format!("zone:{}", ZONES[zi]);
            pool_boxes.push((id.clone(), pool_box));
            regions.push(make_region(
                id,
                "zone",
                bbox,
                raw_weight,
                density,
                "isotropic",
                driver,
            ));
        }
    }

    (regions, pool_boxes)
}

impl PerceptionPort for OnnxPerceptionBackend {
    fn backend(&self) -> &'static str {
        "jiangtun-onnx-v1"
    }

    fn observe(&self, input: &PerceptionInput<'_>) -> Result<PerceptionSnapshot> {
        let (use_letterbox, active_box, sal_probs, driver_maps, dens_pred, sal_horizons, motion_feel, saccade_points) =
            match &self.kind {
                BackendKind::Single {
                    input_size,
                    use_letterbox,
                    ..
                } => {
                    let (mut rgb_nchw, active_box) = if *use_letterbox {
                        resample_rgba_letterbox_to_nchw_f32(
                            input.rgba,
                            input.width,
                            input.height,
                            *input_size,
                        )?
                    } else {
                        (
                            resample_rgba_to_nchw_f32(
                                input.rgba,
                                input.width,
                                input.height,
                                *input_size,
                            )?,
                            [0.0, 0.0, 1.0, 1.0],
                        )
                    };
                    let (sal, drv, dens, hors) = self.run_inference(&mut rgb_nchw)?;
                    (*use_letterbox, active_box, sal, drv, dens, hors, None, Vec::new())
                }
                BackendKind::Fovea { inner: mutex } => {
                    let (sal, drv, dens, hors, active_box, mfeel, pts) =
                        run_fovea_observe(mutex, input)?;
                    (true, active_box, sal, drv, dens, Some(hors), Some(mfeel), pts)
                }
            };

        let grid = WorkingGrid::from_rgba(input.rgba, input.width, input.height)?;
        let bg_hex = input.canvas.background.as_str();
        let canvas_w = input.canvas.width as f32;
        let canvas_h = input.canvas.height as f32;
        let max_sal_global = sal_probs.iter().copied().fold(0.0f32, f32::max);

        let total_layers = input.layers.len();
        let mut regions: Vec<RegionObservation> = Vec::new();
        let mut region_pool_boxes: Vec<(String, [f32; 4])> = Vec::new();
        let mut excluded_boxes: Vec<[f32; 4]> = Vec::new();
        let mut has_baked_plate = false;
        for (idx, layer) in input.layers.iter().enumerate() {
            let Some(bbox) = clipped_norm_bbox(layer, canvas_w, canvas_h) else {
                continue;
            };
            let is_baked_plate = layer.is_media && (bbox[2] * bbox[3]) >= 0.92;
            if is_baked_plate {
                has_baked_plate = true;
                continue;
            }
            let pool_box = if use_letterbox {
                map_bbox_to_letterbox(bbox, active_box)
            } else {
                bbox
            };
            let (mut raw_weight, variance, sal_peak_ratio, driver) =
                pool_onnx_region(pool_box, &sal_probs, &driver_maps, max_sal_global);
            if layer.kind == "text" && sal_peak_ratio >= 0.45 {
                raw_weight *= 1.15;
            }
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
            excluded_boxes.push(bbox);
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

        let used_zone_fallback = has_baked_plate || regions.is_empty();
        if used_zone_fallback {
            let (zone_regions, zone_pool_boxes) = synthesize_spatial_zone_regions_onnx(
                &sal_probs,
                &driver_maps,
                max_sal_global,
                active_box,
                use_letterbox,
                &grid,
                &excluded_boxes,
            );
            regions.extend(zone_regions);
            region_pool_boxes.extend(zone_pool_boxes);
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

        if used_zone_fallback {
            let kept: Vec<RegionObservation> = regions
                .iter()
                .filter(|r| r.kind != "zone" || r.weight_pct >= 6)
                .cloned()
                .collect();
            if !kept.is_empty() {
                regions = kept;
            } else {
                regions.sort_by(|a, b| {
                    b.weight
                        .partial_cmp(&a.weight)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.id.cmp(&b.id))
                });
                regions.truncate(3);
            }
            let kept_ids: std::collections::HashSet<&str> =
                regions.iter().map(|r| r.id.as_str()).collect();
            region_pool_boxes.retain(|(id, _)| kept_ids.contains(id.as_str()));

            let renorm_total: f32 = regions.iter().map(|r| r.weight).sum();
            if renorm_total > 1e-6 {
                for r in &mut regions {
                    r.weight = round4(r.weight / renorm_total);
                    r.weight_pct = pct_u8(r.weight);
                }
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

        let final_motion = motion_feel.map(|mut mf| {
            // Map foveal saccade points & moving regions onto layer IDs
            let mut sac_ids = Vec::new();
            for [cx, cy] in saccade_points {
                if let Some(r) = regions.iter().find(|reg| {
                    let [x, y, w, h] = reg.bbox;
                    cx >= x && cx <= x + w && cy >= y && cy <= y + h
                }) {
                    sac_ids.push(r.id.clone());
                } else if let Some(first) = scanpath.first() {
                    sac_ids.push(first.clone());
                }
            }
            mf.saccades = sac_ids;
            mf.moving_regions = regions
                .iter()
                .filter(|r| r.driver == "M")
                .map(|r| r.id.clone())
                .collect();
            mf.dead_zone = max_sal_global < 0.004;
            mf
        });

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
            motion_feel: final_motion,
        })
    }
}

fn luma_plane_from_nchw(nchw: &[f32], side: usize) -> Vec<f32> {
    let plane = side * side;
    let mut out = vec![0.0f32; plane];
    for i in 0..plane {
        out[i] = 0.2126 * nchw[i] + 0.7152 * nchw[plane + i] + 0.0722 * nchw[2 * plane + i];
    }
    out
}

fn select_next_saccade_rs(
    sal_32: &[f32],
    visited_32: &[f32],
    active_box: [f32; 4],
    orig_w: u32,
    orig_h: u32,
    prev_centers_orig: &[[f32; 2]],
) -> ([f32; 2], [f32; 4], [f32; 4]) {
    let [lx0, ly0, lw, lh] = active_box;
    let gx0 = ((lx0 * SAL_GRID as f32).floor() as usize).min(SAL_GRID - 1);
    let gy0 = ((ly0 * SAL_GRID as f32).floor() as usize).min(SAL_GRID - 1);
    let gx1 = (((lx0 + lw) * SAL_GRID as f32).ceil() as usize).clamp(gx0 + 1, SAL_GRID);
    let gy1 = (((ly0 + lh) * SAL_GRID as f32).ceil() as usize).clamp(gy0 + 1, SAL_GRID);
    let inv_2s2 = 1.0 / (2.0 * FOVEA_REPULSION_SIGMA * FOVEA_REPULSION_SIGMA);

    let mut best_score = f32::NEG_INFINITY;
    let mut best_x = gx0;
    let mut best_y = gy0;
    for y in gy0..gy1 {
        let cy_g = (((y as f32 + 0.5) / SAL_GRID as f32) - ly0) / lh.max(1e-6);
        let oy_g = cy_g.clamp(0.0, 1.0);
        for x in gx0..gx1 {
            let idx = y * SAL_GRID + x;
            let mut sc =
                sal_32[idx].max(0.0) * (1.0 - FOVEA_IOR_STRENGTH * visited_32[idx].clamp(0.0, 1.0));
            if !prev_centers_orig.is_empty() {
                let ox_g = ((((x as f32 + 0.5) / SAL_GRID as f32) - lx0) / lw.max(1e-6)).clamp(0.0, 1.0);
                let mut rep = 1.0f32;
                for pc in prev_centers_orig {
                    let dx = ox_g - pc[0];
                    let dy = oy_g - pc[1];
                    rep *= 1.0 - 0.90 * (-(dx * dx + dy * dy) * inv_2s2).exp();
                }
                sc *= rep;
            }
            if sc > best_score {
                best_score = sc;
                best_x = x;
                best_y = y;
            }
        }
    }

    let cx_lb = (best_x as f32 + 0.5) / SAL_GRID as f32;
    let cy_lb = (best_y as f32 + 0.5) / SAL_GRID as f32;
    let cx_orig = ((cx_lb - lx0) / lw.max(1e-6)).clamp(0.0, 1.0);
    let cy_orig = ((cy_lb - ly0) / lh.max(1e-6)).clamp(0.0, 1.0);

    let wf = orig_w.max(1) as f32;
    let hf = orig_h.max(1) as f32;
    let mut side_px = FOVEA_CROP_FRAC * wf.min(hf);
    if wf.max(hf) <= 2.0 * wf.min(hf) {
        side_px = side_px.max(0.25 * wf.max(hf));
    }
    let hw = (0.5 * side_px / wf).min(0.5);
    let hh = (0.5 * side_px / hf).min(0.5);
    let c_x = cx_orig.clamp(hw, 1.0 - hw);
    let c_y = cy_orig.clamp(hh, 1.0 - hh);
    let crop_orig = [c_x - hw, c_y - hh, c_x + hw, c_y + hh];
    let crop_lb = [
        (lx0 + crop_orig[0] * lw).clamp(0.0, 1.0),
        (ly0 + crop_orig[1] * lh).clamp(0.0, 1.0),
        (lx0 + crop_orig[2] * lw).clamp(0.0, 1.0),
        (ly0 + crop_orig[3] * lh).clamp(0.0, 1.0),
    ];
    ([cx_orig, cy_orig], crop_orig, crop_lb)
}

fn crop_rgba_fovea_to_nchw_f32(
    rgba: &[u8],
    width: u32,
    height: u32,
    crop_orig: [f32; 4],
) -> Vec<f32> {
    let sw = width.max(1) as usize;
    let sh = height.max(1) as usize;
    let x0 = ((crop_orig[0] * sw as f32).round() as usize).min(sw - 1);
    let y0 = ((crop_orig[1] * sh as f32).round() as usize).min(sh - 1);
    let x1 = ((crop_orig[2] * sw as f32).round() as usize).clamp(x0 + 1, sw);
    let y1 = ((crop_orig[3] * sh as f32).round() as usize).clamp(y0 + 1, sh);
    let cw = (x1 - x0) as f32;
    let ch = (y1 - y0) as f32;
    let plane = FOVEA_PATCH_SIZE * FOVEA_PATCH_SIZE;
    let mut out = vec![0.0f32; 3 * plane];

    for dy in 0..FOVEA_PATCH_SIZE {
        let fy = (y0 as f32 + (dy as f32 + 0.5) * ch / FOVEA_PATCH_SIZE as f32 - 0.5)
            .clamp(0.0, (sh - 1) as f32);
        let sy = fy.round() as usize;
        for dx in 0..FOVEA_PATCH_SIZE {
            let fx = (x0 as f32 + (dx as f32 + 0.5) * cw / FOVEA_PATCH_SIZE as f32 - 0.5)
                .clamp(0.0, (sw - 1) as f32);
            let sx = fx.round() as usize;
            let i = (sy * sw + sx) * 4;
            let a = rgba[i + 3] as f32 / 255.0;
            let dst = dy * FOVEA_PATCH_SIZE + dx;
            out[dst] = (rgba[i] as f32 / 255.0) * a;
            out[plane + dst] = (rgba[i + 1] as f32 / 255.0) * a;
            out[2 * plane + dst] = (rgba[i + 2] as f32 / 255.0) * a;
        }
    }
    out
}

fn paste_fovea_to_canvas_rs(f_fov: &[f32], crop_lb: [f32; 4]) -> (Vec<f32>, Vec<f32>) {
    let plane = SAL_GRID * SAL_GRID;
    let mut canvas = vec![0.0f32; FOVEA_PERIPH_DIM * plane];
    let mut mask = vec![0.0f32; plane];

    let x0 = ((crop_lb[0] * SAL_GRID as f32).round() as usize).min(SAL_GRID - 1);
    let y0 = ((crop_lb[1] * SAL_GRID as f32).round() as usize).min(SAL_GRID - 1);
    let x1 = ((crop_lb[2] * SAL_GRID as f32).round() as usize).clamp(x0 + 1, SAL_GRID);
    let y1 = ((crop_lb[3] * SAL_GRID as f32).round() as usize).clamp(y0 + 1, SAL_GRID);
    let tw = x1 - x0;
    let th = y1 - y0;

    let src_plane = FOVEA_PATCH_GRID * FOVEA_PATCH_GRID;
    for ry in 0..th {
        let wy = (std::f32::consts::PI * (ry as f32 + 1.0) / (th as f32 + 1.0)).sin().powi(2);
        let sy = (((ry as f32 + 0.5) * FOVEA_PATCH_GRID as f32 / th as f32).floor() as usize)
            .min(FOVEA_PATCH_GRID - 1);
        for rx in 0..tw {
            let wx = (std::f32::consts::PI * (rx as f32 + 1.0) / (tw as f32 + 1.0)).sin().powi(2);
            let win = (wy * wx).clamp(0.0, 1.0);
            let sx = (((rx as f32 + 0.5) * FOVEA_PATCH_GRID as f32 / tw as f32).floor() as usize)
                .min(FOVEA_PATCH_GRID - 1);
            let dst = (y0 + ry) * SAL_GRID + (x0 + rx);
            let src = sy * FOVEA_PATCH_GRID + sx;
            mask[dst] = win;
            for c in 0..FOVEA_PERIPH_DIM {
                canvas[c * plane + dst] = f_fov[c * src_plane + src] * win;
            }
        }
    }
    (canvas, mask)
}

unsafe fn make_f32_tensor(
    fns: &OrtFns,
    mem_info: *mut OrtMemoryInfo,
    buf: &mut [f32],
    shape: &[i64],
) -> Result<*mut OrtValue> {
    let mut tensor: *mut OrtValue = ptr::null_mut();
    let st = unsafe {
        (fns.create_tensor_with_data)(
            mem_info,
            buf.as_mut_ptr().cast::<c_void>(),
            std::mem::size_of_val(buf),
            shape.as_ptr(),
            shape.len(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut tensor,
        )
    };
    unsafe { fns.check_status(st, "CreateTensorWithData")? };
    Ok(tensor)
}

#[allow(clippy::type_complexity)]
fn run_fovea_observe(
    mutex: &Mutex<FoveaSessionsInner>,
    input: &PerceptionInput<'_>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, [f32; 4], MotionFeeling, Vec<[f32; 2]>)> {
    let (mut rgb_160, active_box) =
        resample_rgba_letterbox_to_nchw_f32(input.rgba, input.width, input.height, FOVEA_PERIPH_SIZE)?;
    let cur_luma = luma_plane_from_nchw(&rgb_160, FOVEA_PERIPH_SIZE);

    let mut inner = mutex
        .lock()
        .map_err(|_| PerceptionError("fovea session mutex poisoned".to_string()))?;

    let mean_dl = if inner.state.frame_idx == 0 {
        0.0f32
    } else {
        let sum: f32 = cur_luma
            .iter()
            .zip(inner.state.prev_luma.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        sum / cur_luma.len() as f32
    };

    let is_first = inner.state.frame_idx == 0;
    let is_doc_edit = !is_first && input.doc_revision != inner.state.prev_doc_revision;
    let is_cut = !is_first && (mean_dl > 0.22 || is_doc_edit);
    let is_streaming = !is_first && !is_cut && mean_dl > 0.005;

    let mut prev_luma_in = if is_first || is_cut {
        cur_luma.clone()
    } else {
        inner.state.prev_luma.clone()
    };
    if is_first || is_cut {
        inner.state.reset_memory();
    } else if is_streaming {
        for v in &mut inner.state.visited {
            *v *= 0.65;
        }
    }

    // 1) Run PeripheralEncoder(rgb_160, prev_luma_160) -> (f_periph, r_periph)
    let (mut f_periph, mut r_periph) = unsafe {
        let t_rgb = make_f32_tensor(
            &inner.fns,
            inner.mem_info,
            &mut rgb_160,
            &[1, 3, FOVEA_PERIPH_SIZE as i64, FOVEA_PERIPH_SIZE as i64],
        )?;
        let t_lum = make_f32_tensor(
            &inner.fns,
            inner.mem_info,
            &mut prev_luma_in,
            &[1, 1, FOVEA_PERIPH_SIZE as i64, FOVEA_PERIPH_SIZE as i64],
        )?;
        let in_names = [
            CString::new("rgb").unwrap(),
            CString::new("prev_luma").unwrap(),
        ];
        let out_names = [
            CString::new("f_periph").unwrap(),
            CString::new("r_periph").unwrap(),
        ];
        let in_ptrs = [t_rgb as *const OrtValue, t_lum as *const OrtValue];
        let in_n = [in_names[0].as_ptr(), in_names[1].as_ptr()];
        let out_n = [out_names[0].as_ptr(), out_names[1].as_ptr()];
        let mut outs: [*mut OrtValue; 2] = [ptr::null_mut(); 2];
        let st = (inner.fns.run)(
            inner.periph,
            ptr::null(),
            in_n.as_ptr(),
            in_ptrs.as_ptr(),
            2,
            out_n.as_ptr(),
            2,
            outs.as_mut_ptr(),
        );
        let res = inner.fns.check_status(st, "Run(periph)").and_then(|_| {
            let plane = SAL_GRID * SAL_GRID;
            let fp = copy_output_f32(&inner.fns, outs[0], FOVEA_PERIPH_DIM * plane, "f_periph")?;
            let rp = copy_output_f32(&inner.fns, outs[1], FOVEA_RET_DIM * plane, "r_periph")?;
            Ok((fp, rp))
        });
        (inner.fns.release_value)(t_rgb);
        (inner.fns.release_value)(t_lum);
        for o in &mut outs {
            if !o.is_null() {
                (inner.fns.release_value)(*o);
            }
        }
        res?
    };

    let plane = SAL_GRID * SAL_GRID;
    let c_in_names = [
        CString::new("f_periph").unwrap(),
        CString::new("r_periph").unwrap(),
        CString::new("f_fov_canvas").unwrap(),
        CString::new("fov_mask").unwrap(),
        CString::new("h_in").unwrap(),
        CString::new("visited_in").unwrap(),
        CString::new("prev_sal").unwrap(),
    ];
    let c_out_names = [
        CString::new("sal_probs").unwrap(),
        CString::new("driver_maps").unwrap(),
        CString::new("dens_pred").unwrap(),
        CString::new("h_out").unwrap(),
        CString::new("visited_out").unwrap(),
    ];
    let p_in_name = CString::new("fov_rgb").unwrap();
    let p_out_name = CString::new("f_fov").unwrap();

    let run_cortex_step = |inn: &FoveaSessionsInner,
                           fp: &mut [f32],
                           rp: &mut [f32],
                           fov_c: &mut [f32],
                           fov_m: &mut [f32],
                           h_in: &mut [f32],
                           vis_in: &mut [f32],
                           ps: &mut [f32]|
     -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        unsafe {
            let sg = SAL_GRID as i64;
            let t0 = make_f32_tensor(&inn.fns, inn.mem_info, fp, &[1, FOVEA_PERIPH_DIM as i64, sg, sg])?;
            let t1 = make_f32_tensor(&inn.fns, inn.mem_info, rp, &[1, FOVEA_RET_DIM as i64, sg, sg])?;
            let t2 = make_f32_tensor(&inn.fns, inn.mem_info, fov_c, &[1, FOVEA_PERIPH_DIM as i64, sg, sg])?;
            let t3 = make_f32_tensor(&inn.fns, inn.mem_info, fov_m, &[1, 1, sg, sg])?;
            let t4 = make_f32_tensor(&inn.fns, inn.mem_info, h_in, &[1, FOVEA_CORTEX_DIM as i64, sg, sg])?;
            let t5 = make_f32_tensor(&inn.fns, inn.mem_info, vis_in, &[1, 1, sg, sg])?;
            let t6 = make_f32_tensor(&inn.fns, inn.mem_info, ps, &[1, 1, sg, sg])?;
            let in_ptrs = [t0, t1, t2, t3, t4, t5, t6].map(|p| p as *const OrtValue);
            let in_n = c_in_names.each_ref().map(|s| s.as_ptr());
            let out_n = c_out_names.each_ref().map(|s| s.as_ptr());
            let mut outs: [*mut OrtValue; 5] = [ptr::null_mut(); 5];
            let st = (inn.fns.run)(
                inn.cortex,
                ptr::null(),
                in_n.as_ptr(),
                in_ptrs.as_ptr(),
                7,
                out_n.as_ptr(),
                5,
                outs.as_mut_ptr(),
            );
            let res = inn.fns.check_status(st, "Run(cortex)").and_then(|_| {
                Ok((
                    copy_output_f32(&inn.fns, outs[0], plane, "sal_probs")?,
                    copy_output_f32(&inn.fns, outs[1], DRIVER_CHANNELS * plane, "driver_maps")?,
                    copy_output_f32(&inn.fns, outs[2], DENS_DIM, "dens_pred")?,
                    copy_output_f32(&inn.fns, outs[3], FOVEA_CORTEX_DIM * plane, "h_out")?,
                    copy_output_f32(&inn.fns, outs[4], plane, "visited_out")?,
                ))
            });
            for p in [t0, t1, t2, t3, t4, t5, t6] {
                (inn.fns.release_value)(p);
            }
            for o in &mut outs {
                if !o.is_null() {
                    (inn.fns.release_value)(*o);
                }
            }
            res
        }
    };

    let max_saccades = if is_streaming { 1usize } else { 5usize };
    let mut horizons = vec![0.0f32; HORIZON_CHANNELS * plane];
    let mut saccade_pts = Vec::with_capacity(max_saccades);

    // t=0 peripheral glance on static / cut
    let (mut sal_out, mut drv_out, mut dens_out);
    if !is_streaming {
        let mut zf = vec![0.0f32; FOVEA_PERIPH_DIM * plane];
        let mut zm = vec![0.0f32; plane];
        let mut h_in = inner.state.h.clone();
        let mut vis_in = inner.state.visited.clone();
        let mut ps_in = inner.state.prev_sal.clone();
        let (s0, d0, de0, h0, v0) =
            run_cortex_step(&inner, &mut f_periph, &mut r_periph, &mut zf, &mut zm, &mut h_in, &mut vis_in, &mut ps_in)?;
        inner.state.h = h0;
        inner.state.visited = v0;
        inner.state.prev_sal = s0.clone();
        sal_out = s0;
        drv_out = d0;
        dens_out = de0;
    } else {
        sal_out = inner.state.prev_sal.clone();
        drv_out = vec![0.0f32; DRIVER_CHANNELS * plane];
        dens_out = vec![0.0f32; DENS_DIM];
    }

    for hop in 0..max_saccades {
        let (center_orig, crop_orig, crop_lb) = select_next_saccade_rs(
            &inner.state.prev_sal,
            &inner.state.visited,
            active_box,
            input.width,
            input.height,
            &saccade_pts,
        );
        saccade_pts.push(center_orig);
        let mut fov_rgb = crop_rgba_fovea_to_nchw_f32(input.rgba, input.width, input.height, crop_orig);
        let f_fov = unsafe {
            let t_fov = make_f32_tensor(
                &inner.fns,
                inner.mem_info,
                &mut fov_rgb,
                &[1, 3, FOVEA_PATCH_SIZE as i64, FOVEA_PATCH_SIZE as i64],
            )?;
            let in_ptrs = [t_fov as *const OrtValue];
            let in_n = [p_in_name.as_ptr()];
            let out_n = [p_out_name.as_ptr()];
            let mut out_ptr: *mut OrtValue = ptr::null_mut();
            let st = (inner.fns.run)(
                inner.patch,
                ptr::null(),
                in_n.as_ptr(),
                in_ptrs.as_ptr(),
                1,
                out_n.as_ptr(),
                1,
                &mut out_ptr,
            );
            let res = inner.fns.check_status(st, "Run(patch)").and_then(|_| {
                copy_output_f32(
                    &inner.fns,
                    out_ptr,
                    FOVEA_PERIPH_DIM * FOVEA_PATCH_GRID * FOVEA_PATCH_GRID,
                    "f_fov",
                )
            });
            (inner.fns.release_value)(t_fov);
            if !out_ptr.is_null() {
                (inner.fns.release_value)(out_ptr);
            }
            res?
        };
        let (mut fov_canvas, mut fov_mask) = paste_fovea_to_canvas_rs(&f_fov, crop_lb);
        let mut h_in = inner.state.h.clone();
        let mut vis_in = inner.state.visited.clone();
        let mut ps_in = inner.state.prev_sal.clone();
        let (sk, dk, dek, hk, vk) = run_cortex_step(
            &inner,
            &mut f_periph,
            &mut r_periph,
            &mut fov_canvas,
            &mut fov_mask,
            &mut h_in,
            &mut vis_in,
            &mut ps_in,
        )?;
        let l1_delta: f32 = sk
            .iter()
            .zip(inner.state.prev_sal.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        inner.state.h = hk;
        inner.state.visited = vk;
        inner.state.prev_sal = sk.clone();
        if !is_streaming {
            if hop == 0 {
                horizons[0..plane].copy_from_slice(&sk);
            } else if hop == 1 {
                horizons[plane..2 * plane].copy_from_slice(&sk);
            }
            if hop >= 2 {
                horizons[2 * plane..3 * plane].copy_from_slice(&sk);
            }
        }
        sal_out = sk;
        drv_out = dk;
        dens_out = dek;
        // Adaptive early stopping on static scans: always run >= 3 hops, stop
        // early once the saliency map converges (L1 delta < 0.025).
        if !is_streaming && hop >= 2 && l1_delta < 0.025 {
            break;
        }
    }

    if is_streaming {
        for ch in 0..HORIZON_CHANNELS {
            horizons[ch * plane..(ch + 1) * plane].copy_from_slice(&sal_out);
        }
    }

    let new_peak = saccade_pts.first().copied();
    let whiplash_pct = if is_cut
        && let (Some(prev), Some(cur)) = (inner.state.prev_peak_xy, new_peak)
    {
        let dx = cur[0] - prev[0];
        let dy = cur[1] - prev[1];
        ((dx * dx + dy * dy).sqrt() / std::f32::consts::SQRT_2 * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8
    } else {
        0
    };
    inner.state.prev_peak_xy = new_peak;
    inner.state.prev_luma = cur_luma;
    inner.state.prev_doc_revision = input.doc_revision;
    inner.state.frame_idx += 1;

    let status = if is_cut {
        "scene_cut"
    } else if is_streaming {
        "streaming"
    } else {
        "static_frame"
    };
    let mfeel = MotionFeeling {
        status: status.to_string(),
        delta_pct: (mean_dl * 100.0).round().clamp(0.0, 100.0) as u8,
        whiplash_pct,
        moving_regions: Vec::new(),
        unread_regions: Vec::new(),
        dead_zone: false,
        saccades: Vec::new(),
    };

    Ok((sal_out, drv_out, dens_out, horizons, active_box, mfeel, saccade_pts))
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
        if backend.has_horizons() {
            let h = snap.horizons.as_ref().expect("expected temporal horizons");
            assert!(!h.h1s.is_empty() && !h.h3s.is_empty() && !h.h7s.is_empty(), "{h:?}");
        }
        if backend.is_fovea() {
            let m = snap.motion_feel.as_ref().expect("expected motion feel");
            assert!(!m.saccades.is_empty(), "{m:?}");
        }
    }

    #[test]
    fn baked_full_canvas_plate_synthesizes_spatial_zones_instead_of_single_100pct() {
        let (w, h) = (180u32, 180u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[0x10, 0x14, 0x1C, 0xFF]);
        }
        fill_rect(&mut rgba, w, h, 70, 12, 40, 40, [0xFF, 0xF0, 0xE0]);
        fill_rect(&mut rgba, w, h, 130, 130, 36, 36, [0xFF, 0x45, 0x25]);

        let grid = WorkingGrid::from_rgba(&rgba, w, h).unwrap();
        let plane = SAL_GRID * SAL_GRID;
        let mut sal = vec![0.0005f32; plane];
        let mut drv = vec![0.0f32; DRIVER_CHANNELS * plane];
        // Peak in TC (col 1, row 0) and BR (col 2, row 2).
        sal[3 * SAL_GRID + 15] = 0.45;
        drv[3 * SAL_GRID + 15] = 1.0; // L
        sal[26 * SAL_GRID + 26] = 0.30;
        drv[plane + 26 * SAL_GRID + 26] = 1.0; // C

        let (zones, pool_boxes) = synthesize_spatial_zone_regions_onnx(
            &sal,
            &drv,
            0.45,
            [0.0, 0.0, 1.0, 1.0],
            false,
            &grid,
            &[],
        );
        assert_eq!(zones.len(), 9);
        assert_eq!(pool_boxes.len(), 9);
        let tc = zones.iter().find(|r| r.id == "zone:TC").expect("zone:TC");
        let br = zones.iter().find(|r| r.id == "zone:BR").expect("zone:BR");
        assert!(tc.weight > br.weight, "TC should lead BR");
        assert_eq!(tc.driver, "L");
        assert_eq!(br.driver, "C");
    }

    #[test]
    fn baked_plate_plus_passb_overlay_preserves_overlay_and_uncovered_zones() {
        let (w, h) = (180u32, 180u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[0x10, 0x14, 0x1C, 0xFF]);
        }
        let grid = WorkingGrid::from_rgba(&rgba, w, h).unwrap();
        let plane = SAL_GRID * SAL_GRID;
        let sal = vec![1.0 / plane as f32; plane];
        let drv = vec![0.0f32; DRIVER_CHANNELS * plane];

        // Cover BR with a Pass-B glass overlay.
        let excluded = [[0.67f32, 0.67, 0.30, 0.30]];
        let (zones, _) = synthesize_spatial_zone_regions_onnx(
            &sal,
            &drv,
            1.0 / plane as f32,
            [0.0, 0.0, 1.0, 1.0],
            false,
            &grid,
            &excluded,
        );
        assert_eq!(zones.len(), 8);
        assert!(zones.iter().all(|r| r.id != "zone:BR"));
        assert!(zones.iter().any(|r| r.id == "zone:TC"));
    }
}
