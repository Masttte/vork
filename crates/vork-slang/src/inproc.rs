//! In-process thread-local libslang sessions for checked material compilation,
//! token preprocessing (-E), and stdlib .slang-module precompilation.
use super::filesystem::{self, CheckedImport, Observations, VirtualFiles};
use super::*;
use std::ffi::{CStr, CString, c_char, c_int, c_void};

#[repr(C)]
struct VorkInprocWorker {
    _private: [u8; 0],
}

type ReadFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_char,
    *const c_char,
    *mut *const u8,
    *mut usize,
) -> c_int;

type EmitFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *const c_void, usize);

unsafe extern "C" {
    fn vork_slang_inproc_create(
        library: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut VorkInprocWorker;
    fn vork_slang_inproc_destroy(worker: *mut VorkInprocWorker);
    fn vork_slang_inproc_compile(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        material_module: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
        in_memory_output: c_int,
    ) -> c_int;
    fn vork_slang_inproc_preprocess(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
    ) -> c_int;
    fn vork_slang_inproc_precompile(
        worker: *mut VorkInprocWorker,
        compiler_dir: *const c_char,
        argc: c_int,
        argv: *const *const c_char,
        mod_count: c_int,
        mod_names: *const *const c_char,
        context: *mut c_void,
        read: ReadFn,
        emit: EmitFn,
    ) -> c_int;
}

struct InprocWorker(*mut VorkInprocWorker);
impl Drop for InprocWorker {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { vork_slang_inproc_destroy(self.0) };
        }
    }
}

impl InprocWorker {
    fn create(library: &Path) -> Result<Self> {
        let lib_c = CString::new(filesystem::compiler_path(library))?;
        let mut err_buf = [0u8; 512];
        let ptr = unsafe {
            vork_slang_inproc_create(
                lib_c.as_ptr(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("in-process Slang init failed: {msg}");
        }
        Ok(Self(ptr))
    }
}

// Slang 2026.21 installs the global session's root AST builder in TLS.
// Session destruction clears only the calling thread's pointer. Moving even
// an idle worker can leave its creator reflecting through a freed builder.
// Keep the worker in its thread's scope and share only retirement accounting.
#[derive(Default)]
struct Batch {
    used: std::sync::atomic::AtomicBool,
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
impl Drop for Batch {
    fn drop(&mut self) {
        if *self.used.get_mut() {
            crate::compile_memory::trim_after_sessions();
        }
    }
}

#[derive(Clone, Default)]
pub struct CompilerBatch(std::sync::Arc<Batch>);

#[derive(Default)]
struct Local {
    // Drop the session before the last batch handle trims freed pages.
    worker: Option<(blake3::Hash, InprocWorker)>,
    batch: CompilerBatch,
}

thread_local! {
    static CURRENT: std::cell::RefCell<Local> = std::cell::RefCell::new(Local::default());
}

#[must_use]
pub struct CompilerScope {
    previous: Option<Local>,
}

impl Drop for CompilerScope {
    fn drop(&mut self) {
        CURRENT.replace(self.previous.take().unwrap());
    }
}

impl CompilerBatch {
    pub fn current() -> Self {
        CURRENT.with_borrow(|local| local.batch.clone())
    }

    pub fn enter(self) -> CompilerScope {
        CompilerScope {
            previous: Some(CURRENT.replace(Local { worker: None, batch: self })),
        }
    }
}

#[cfg(test)]
pub(super) fn isolate_guard() -> CompilerScope {
    CompilerBatch::default().enter()
}

fn with_worker<T>(
    executable: &Path,
    run: impl FnOnce(&mut InprocWorker, &Path) -> Result<T>,
) -> Result<T> {
    let lib = filesystem::library_path(executable)?;
    let compiler_dir = executable
        .canonicalize()?
        .parent()
        .context("Slang compiler directory")?
        .to_path_buf();
    let key = blake3::hash(lib.as_os_str().as_encoded_bytes());
    CURRENT.with_borrow_mut(|local| {
        if local.worker.as_ref().is_none_or(|(k, _)| *k != key) {
            local.worker = Some((key, InprocWorker::create(&lib)?));
            local.batch.0.used.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        run(&mut local.worker.as_mut().unwrap().1, &compiler_dir)
    })
}

pub(super) struct InMemoryResult {
    pub output_code: Vec<u8>,
    pub effects_code: Vec<u8>,
    pub reflection_json: Vec<u8>,
    pub reflection_decls: Vec<u8>,
    pub surface_return: Vec<u8>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub dependencies: BTreeMap<PathBuf, Vec<PathBuf>>,
    pub observations: Observations,
    pub route: &'static [u8],
}

struct CallbackContext<'a> {
    state: &'a mut filesystem::State,
    answer: Vec<u8>,
    output_code: Vec<u8>,
    effects_code: Vec<u8>,
    reflection_json: Vec<u8>,
    reflection_decls: Vec<u8>,
    surface_return: Vec<u8>,
    precompiled: BTreeMap<String, Vec<u8>>,
}

unsafe extern "C" fn read_cb(
    ctx: *mut c_void,
    op: c_int,
    name: *const c_char,
    extra: *const c_char,
    out_data: *mut *const u8,
    out_size: *mut usize,
) -> c_int {
    let ctx = unsafe { &mut *(ctx as *mut CallbackContext<'_>) };
    let name_str = if name.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(name) }.to_str() {
            Ok(s) => s,
            Err(_) => return -1,
        }
    };
    let extra_str = if extra.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(extra) }.to_str().ok()
    };
    match ctx.state.read(op, name_str, extra_str) {
        Some(bytes) => {
            ctx.answer = bytes;
            unsafe {
                *out_data = ctx.answer.as_ptr();
                *out_size = ctx.answer.len();
            }
            0
        }
        None => -1,
    }
}

unsafe extern "C" fn emit_cb(
    ctx: *mut c_void,
    channel: c_int,
    name: *const c_char,
    data: *const c_void,
    size: usize,
) {
    let ctx = unsafe { &mut *(ctx as *mut CallbackContext<'_>) };
    let slice = if size == 0 || data.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data as *const u8, size) }
    };
    match channel {
        1 => ctx.state.stdout.extend_from_slice(slice),
        2 => ctx.state.stderr.extend_from_slice(slice),
        3 => {
            if !name.is_null()
                && let (Ok(depfile), Ok(dep)) = (
                    unsafe { CStr::from_ptr(name) }.to_str(),
                    std::str::from_utf8(slice),
                )
            {
                ctx.state.record_dependency(depfile, dep);
            }
        }
        5 => ctx.output_code.extend_from_slice(slice),
        6 => ctx.reflection_json.extend_from_slice(slice),
        7 => ctx.reflection_decls.extend_from_slice(slice),
        8 => {
            if !name.is_null()
                && let Ok(mod_name) = unsafe { CStr::from_ptr(name) }.to_str()
            {
                ctx.precompiled.insert(mod_name.to_owned(), slice.to_vec());
            }
        }
        9 => ctx.effects_code.extend_from_slice(slice),
        10 => ctx.surface_return.extend_from_slice(slice),
        _ => {}
    }
}

/// Attempt a checked compilation in-process.
/// Returns `Ok(Some(result))` when handled in-process, `Ok(None)` when declined
/// (caller must fall back to ordinary request).
pub(super) fn try_compile_checked(
    executable: &Path,
    root: &Path,
    args: &[String],
    mode: CheckedImport<'_>,
    virtual_files: Option<VirtualFiles>,
    in_memory_output: bool,
) -> Result<Option<InMemoryResult>> {
    let mode_c = CString::new(mode.wire_name())?;
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), None, virtual_files);
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_compile(
                worker.0,
                dir_c.as_ptr(),
                mode_c.as_ptr(),
                ptrs.len() as c_int,
                ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
                i32::from(in_memory_output),
            )
        };
        if status <= 0 {
            return Ok(None);
        }
        let route = if status == 1 {
            b"fresh".as_slice()
        } else {
            b"reused".as_slice()
        };
        let output_code = ctx.output_code;
        let effects_code = ctx.effects_code;
        let reflection_json = ctx.reflection_json;
        let reflection_decls = ctx.reflection_decls;
        let surface_return = ctx.surface_return;
        Ok(Some(InMemoryResult {
            output_code,
            effects_code,
            reflection_json,
            reflection_decls,
            surface_return,
            stdout: state.stdout,
            stderr: state.stderr,
            dependencies: state.dependencies,
            observations: state.observations,
            route,
        }))
    })
}

/// Run Slang `-E` token preprocessing in-process against a recorded observation
/// snapshot (zero child process spawn, zero IPC).
pub(super) fn preprocess(
    executable: &Path,
    root: &Path,
    args: &[String],
    observations: &Observations,
) -> Result<(bool, Vec<u8>, Vec<u8>)> {
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), Some(observations), None);
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_preprocess(
                worker.0,
                dir_c.as_ptr(),
                ptrs.len() as c_int,
                ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
            )
        };
        ensure!(
            state.unobserved.is_empty(),
            "Slang preprocess requested uncaptured inputs: {:?}",
            state.unobserved
        );
        Ok((status == 0, state.stdout, state.stderr))
    })
}

/// Precompile built-in library modules into serialized `.slang-module` IR blobs.
pub(super) fn precompile_modules(
    executable: &Path,
    root: &Path,
    args: &[String],
    mod_names: &[&str],
    virtual_files: VirtualFiles,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let c_args: Vec<CString> = args
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()?;
    let arg_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    let c_mods: Vec<CString> = mod_names
        .iter()
        .map(|m| CString::new(*m))
        .collect::<std::result::Result<_, _>>()?;
    let mod_ptrs: Vec<*const c_char> = c_mods.iter().map(|s| s.as_ptr()).collect();

    with_worker(executable, |worker, compiler_dir| {
        let dir_c = CString::new(filesystem::compiler_path(compiler_dir))?;
        let mut state = filesystem::State::new(root.to_path_buf(), None, Some(virtual_files));
        let mut ctx = CallbackContext {
            state: &mut state,
            answer: Vec::new(),
            output_code: Vec::new(),
            effects_code: Vec::new(),
            reflection_json: Vec::new(),
            reflection_decls: Vec::new(),
            surface_return: Vec::new(),
            precompiled: BTreeMap::new(),
        };
        let status = unsafe {
            vork_slang_inproc_precompile(
                worker.0,
                dir_c.as_ptr(),
                arg_ptrs.len() as c_int,
                arg_ptrs.as_ptr(),
                mod_ptrs.len() as c_int,
                mod_ptrs.as_ptr(),
                (&mut ctx as *mut CallbackContext<'_>) as *mut c_void,
                read_cb,
                emit_cb,
            )
        };
        ensure!(
            status == 0,
            "Slang stdlib precompile failed: {}",
            String::from_utf8_lossy(&state.stderr)
        );
        Ok(ctx.precompiled)
    })
}

#[cfg(test)]
#[test]
fn preparation_error_drops_idle_workers() {
    let batch = CompilerBatch::default();
    let weak = std::sync::Arc::downgrade(&batch.0);
    let failed = (|| -> Result<()> {
        let _scope = batch.enter();
        with_worker(&Compiler::discover().executable, |_, _| Ok(())).unwrap();
        assert!(CURRENT.with_borrow(|local| local.worker.is_some()));
        bail!("stop preparation")
    })();
    assert!(failed.is_err());
    assert!(weak.upgrade().is_none());
}

#[cfg(test)]
#[test]
fn late_return_retires_only_its_batch() -> Result<()> {
    let compiler = Compiler::discover();
    let other = CompilerBatch::default();
    let _other = other.clone().enter();
    let warm = with_worker(&compiler.executable, |worker, _| Ok(worker.0))?;
    let scope = CompilerBatch::default().enter();
    let owner = with_worker(&compiler.executable, |worker, _| Ok(worker.0 as usize))?;
    let task = CompilerBatch::current();
    let weak = std::sync::Arc::downgrade(&task.0);
    std::thread::scope(|threads| -> Result<()> {
        let (started, active) = std::sync::mpsc::channel();
        let (done, wait) = std::sync::mpsc::channel();
        let executable = &compiler.executable;
        let late = threads.spawn(move || {
            let _scope = task.enter();
            with_worker(executable, |worker, _| {
                assert_ne!(worker.0 as usize, owner);
                started.send(())?;
                wait.recv()?;
                Ok(())
            })
        });
        active.recv()?;
        drop(scope);
        assert!(weak.upgrade().is_some());
        done.send(())?;
        late.join().unwrap()
    })?;
    assert!(weak.upgrade().is_none());
    with_worker(&compiler.executable, |worker, _| {
        assert_eq!(worker.0, warm);
        Ok(())
    })
}
