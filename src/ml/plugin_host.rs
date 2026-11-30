use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

use crate::audio::io::StereoAudioBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PluginFormat {
    Clap,
    Vst3,
}

impl PluginFormat {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Clap => "CLAP",
            Self::Vst3 => "VST3",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiscoveredPlugin {
    pub name: String,
    pub path: PathBuf,
    pub format: PluginFormat,
}

/// Scans standard OS directories for installed CLAP and VST3 audio plugins.
pub fn scan_system_plugins() -> Vec<DiscoveredPlugin> {
    let mut dirs: Vec<(PathBuf, PluginFormat)> = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if let Ok(cf) = std::env::var("CommonProgramFiles") {
            dirs.push((PathBuf::from(&cf).join("CLAP"), PluginFormat::Clap));
            dirs.push((PathBuf::from(&cf).join("VST3"), PluginFormat::Vst3));
        }
        dirs.push((
            PathBuf::from(r"C:\Program Files\Common Files\CLAP"),
            PluginFormat::Clap,
        ));
        dirs.push((
            PathBuf::from(r"C:\Program Files\Common Files\VST3"),
            PluginFormat::Vst3,
        ));
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            dirs.push((
                PathBuf::from(&local).join("Programs").join("Common").join("CLAP"),
                PluginFormat::Clap,
            ));
            dirs.push((
                PathBuf::from(&local).join("Programs").join("Common").join("VST3"),
                PluginFormat::Vst3,
            ));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            dirs.push((PathBuf::from(&home).join(".clap"), PluginFormat::Clap));
            dirs.push((PathBuf::from(&home).join(".vst3"), PluginFormat::Vst3));
        }
        dirs.push((PathBuf::from("/usr/lib/clap"), PluginFormat::Clap));
        dirs.push((PathBuf::from("/usr/local/lib/clap"), PluginFormat::Clap));
        dirs.push((PathBuf::from("/usr/lib/vst3"), PluginFormat::Vst3));
        dirs.push((PathBuf::from("/usr/local/lib/vst3"), PluginFormat::Vst3));
    }

    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for (dir, fmt) in dirs {
        if !dir.exists() {
            continue;
        }
        collect_plugins_in_dir(&dir, fmt, 0, &mut found, &mut seen);
    }

    found.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    found
}

fn collect_plugins_in_dir(
    dir: &Path,
    fmt: PluginFormat,
    depth: usize,
    out: &mut Vec<DiscoveredPlugin>,
    seen: &mut std::collections::HashSet<PathBuf>,
) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let target_ext = match fmt {
        PluginFormat::Clap => "clap",
        PluginFormat::Vst3 => "vst3",
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let is_target_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case(target_ext))
            .unwrap_or(false);

        if is_target_ext {
            if seen.insert(path.clone()) {
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Unknown Plugin")
                    .to_string();
                out.push(DiscoveredPlugin {
                    name,
                    path,
                    format: fmt,
                });
            }
        } else if path.is_dir() {
            collect_plugins_in_dir(&path, fmt, depth + 1, out, seen);
        }
    }
}

/// Processes `audio` through an external `.clap` plugin (with `wet` mix 0..1).
/// Returns the plugin's display name on success.
pub fn process_with_external_plugin(
    audio: &mut StereoAudioBuffer,
    plugin_path: &Path,
    wet: f32,
) -> Result<String> {
    let ext = plugin_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "vst3" {
        bail!(
            "VST3 plugin '{}' detected. Native in-process hosting requires a .clap plugin (or clap-wrapper).",
            plugin_path.display()
        );
    }
    if ext != "clap" {
        bail!("Unsupported plugin format: {}", plugin_path.display());
    }

    process_clap_plugin(audio, plugin_path, wet.clamp(0.0, 1.0))
}

// ============================================================================
// Minimal CLAP 1.x C-ABI Host (pure Rust FFI via libloading)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapVersion {
    major: u32,
    minor: u32,
    revision: u32,
}

const CLAP_VERSION: ClapVersion = ClapVersion {
    major: 1,
    minor: 2,
    revision: 0,
};

#[repr(C)]
struct ClapPluginEntry {
    clap_version: ClapVersion,
    init: Option<unsafe extern "C" fn(*const c_char) -> bool>,
    deinit: Option<unsafe extern "C" fn()>,
    get_factory: Option<unsafe extern "C" fn(*const c_char) -> *const c_void>,
}

#[repr(C)]
struct ClapPluginDescriptor {
    clap_version: ClapVersion,
    id: *const c_char,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    manual_url: *const c_char,
    support_url: *const c_char,
    version: *const c_char,
    description: *const c_char,
    features: *const *const c_char,
}

#[repr(C)]
struct ClapPluginFactory {
    get_plugin_count: Option<unsafe extern "C" fn(*const ClapPluginFactory) -> u32>,
    get_plugin_descriptor:
        Option<unsafe extern "C" fn(*const ClapPluginFactory, u32) -> *const ClapPluginDescriptor>,
    create_plugin: Option<
        unsafe extern "C" fn(
            *const ClapPluginFactory,
            *const ClapHost,
            *const c_char,
        ) -> *const ClapPlugin,
    >,
}

#[repr(C)]
struct ClapHost {
    clap_version: ClapVersion,
    host_data: *mut c_void,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    version: *const c_char,
    get_extension: Option<unsafe extern "C" fn(*const ClapHost, *const c_char) -> *const c_void>,
    request_restart: Option<unsafe extern "C" fn(*const ClapHost)>,
    request_process: Option<unsafe extern "C" fn(*const ClapHost)>,
    request_callback: Option<unsafe extern "C" fn(*const ClapHost)>,
}

#[repr(C)]
struct ClapInputEvents {
    ctx: *mut c_void,
    size: Option<unsafe extern "C" fn(*const ClapInputEvents) -> u32>,
    get: Option<unsafe extern "C" fn(*const ClapInputEvents, u32) -> *const c_void>,
}

#[repr(C)]
struct ClapOutputEvents {
    ctx: *mut c_void,
    try_push: Option<unsafe extern "C" fn(*const ClapOutputEvents, *const c_void) -> bool>,
}

#[repr(C)]
struct ClapAudioBuffer {
    data32: *mut *mut f32,
    data64: *mut *mut f64,
    channel_count: u32,
    latency: u32,
    constant_mask: u64,
}

#[repr(C)]
struct ClapProcess {
    steady_time: i64,
    frames_count: u32,
    transport: *const c_void,
    audio_inputs: *const ClapAudioBuffer,
    audio_outputs: *const ClapAudioBuffer,
    audio_inputs_count: u32,
    audio_outputs_count: u32,
    in_events: *const ClapInputEvents,
    out_events: *const ClapOutputEvents,
}

#[repr(C)]
struct ClapPlugin {
    desc: *const ClapPluginDescriptor,
    plugin_data: *mut c_void,
    init: Option<unsafe extern "C" fn(*const ClapPlugin) -> bool>,
    destroy: Option<unsafe extern "C" fn(*const ClapPlugin)>,
    activate: Option<unsafe extern "C" fn(*const ClapPlugin, f64, u32, u32) -> bool>,
    deactivate: Option<unsafe extern "C" fn(*const ClapPlugin)>,
    start_processing: Option<unsafe extern "C" fn(*const ClapPlugin) -> bool>,
    stop_processing: Option<unsafe extern "C" fn(*const ClapPlugin)>,
    reset: Option<unsafe extern "C" fn(*const ClapPlugin)>,
    process: Option<unsafe extern "C" fn(*const ClapPlugin, *const ClapProcess) -> i32>,
    get_extension: Option<unsafe extern "C" fn(*const ClapPlugin, *const c_char) -> *const c_void>,
    on_main_thread: Option<unsafe extern "C" fn(*const ClapPlugin)>,
}

unsafe extern "C" fn host_get_extension(_: *const ClapHost, _: *const c_char) -> *const c_void {
    ptr::null()
}
unsafe extern "C" fn host_noop(_: *const ClapHost) {}
unsafe extern "C" fn in_events_size(_: *const ClapInputEvents) -> u32 {
    0
}
unsafe extern "C" fn in_events_get(_: *const ClapInputEvents, _: u32) -> *const c_void {
    ptr::null()
}
unsafe extern "C" fn out_events_push(_: *const ClapOutputEvents, _: *const c_void) -> bool {
    true
}

fn process_clap_plugin(
    audio: &mut StereoAudioBuffer,
    plugin_path: &Path,
    wet: f32,
) -> Result<String> {
    if audio.is_empty() || wet <= 0.001 {
        return Ok("CLAP Bypassed".to_string());
    }

    let path_str = plugin_path
        .to_str()
        .context("Invalid UTF-8 in CLAP plugin path")?;
    let c_path = CString::new(path_str)?;

    unsafe {
        let lib = Library::new(plugin_path)
            .with_context(|| format!("Failed to load CLAP library {}", plugin_path.display()))?;
        let entry_sym: Symbol<*const ClapPluginEntry> = lib
            .get(b"clap_entry\0")
            .context("Missing clap_entry symbol in plugin")?;
        let entry = *entry_sym;
        if entry.is_null() {
            bail!("clap_entry is null");
        }

        if let Some(init_fn) = (*entry).init {
            if !init_fn(c_path.as_ptr()) {
                bail!("CLAP entry init() returned false");
            }
        }

        let factory_id = CString::new("clap.plugin-factory")?;
        let factory_ptr = match (*entry).get_factory {
            Some(f) => f(factory_id.as_ptr()) as *const ClapPluginFactory,
            None => ptr::null(),
        };
        if factory_ptr.is_null() {
            if let Some(deinit_fn) = (*entry).deinit {
                deinit_fn();
            }
            bail!("Plugin does not expose clap.plugin-factory");
        }

        let count = (*factory_ptr)
            .get_plugin_count
            .map(|f| f(factory_ptr))
            .unwrap_or(0);
        if count == 0 {
            if let Some(deinit_fn) = (*entry).deinit {
                deinit_fn();
            }
            bail!("CLAP factory reported 0 plugins");
        }

        let desc = (*factory_ptr)
            .get_plugin_descriptor
            .map(|f| f(factory_ptr, 0))
            .unwrap_or(ptr::null());
        if desc.is_null() || (*desc).id.is_null() {
            if let Some(deinit_fn) = (*entry).deinit {
                deinit_fn();
            }
            bail!("CLAP descriptor 0 is invalid");
        }

        let plugin_name = if !(*desc).name.is_null() {
            CStr::from_ptr((*desc).name).to_string_lossy().into_owned()
        } else {
            plugin_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("CLAP Plugin")
                .to_string()
        };

        let host_name = CString::new("Reviva NexGEN Audio Restorer")?;
        let host_vendor = CString::new("Dr. Vinayak Ashok Bharadi")?;
        let host_url = CString::new("https://github.com/bharadi/RevivaNexGENAudioRestorer")?;
        let host_ver = CString::new("1.0.0")?;

        let host = ClapHost {
            clap_version: CLAP_VERSION,
            host_data: ptr::null_mut(),
            name: host_name.as_ptr(),
            vendor: host_vendor.as_ptr(),
            url: host_url.as_ptr(),
            version: host_ver.as_ptr(),
            get_extension: Some(host_get_extension),
            request_restart: Some(host_noop),
            request_process: Some(host_noop),
            request_callback: Some(host_noop),
        };

        let plugin = (*factory_ptr)
            .create_plugin
            .map(|f| f(factory_ptr, &host, (*desc).id))
            .unwrap_or(ptr::null());
        if plugin.is_null() {
            if let Some(deinit_fn) = (*entry).deinit {
                deinit_fn();
            }
            bail!("Failed to create CLAP plugin instance");
        }

        let block_size: usize = 1024;
        let ok_init = (*plugin).init.map(|f| f(plugin)).unwrap_or(false);
        let ok_act = ok_init
            && (*plugin)
                .activate
                .map(|f| f(plugin, audio.sample_rate as f64, 1, block_size as u32))
                .unwrap_or(false);

        if !ok_act {
            if let Some(destroy_fn) = (*plugin).destroy {
                destroy_fn(plugin);
            }
            if let Some(deinit_fn) = (*entry).deinit {
                deinit_fn();
            }
            bail!("Failed to initialize/activate CLAP plugin '{}'", plugin_name);
        }

        if let Some(start_fn) = (*plugin).start_processing {
            let _ = start_fn(plugin);
        }

        let in_events = ClapInputEvents {
            ctx: ptr::null_mut(),
            size: Some(in_events_size),
            get: Some(in_events_get),
        };
        let out_events = ClapOutputEvents {
            ctx: ptr::null_mut(),
            try_push: Some(out_events_push),
        };

        let mut in_l = vec![0.0_f32; block_size];
        let mut in_r = vec![0.0_f32; block_size];
        let mut out_l = vec![0.0_f32; block_size];
        let mut out_r = vec![0.0_f32; block_size];

        if let Some(process_fn) = (*plugin).process {
            let total = audio.len();
            let mut offset = 0_usize;
            while offset < total {
                let n = (total - offset).min(block_size);
                in_l[..n].copy_from_slice(&audio.left[offset..offset + n]);
                in_r[..n].copy_from_slice(&audio.right[offset..offset + n]);
                out_l[..n].fill(0.0);
                out_r[..n].fill(0.0);

                let mut in_ptrs = [in_l.as_mut_ptr(), in_r.as_mut_ptr()];
                let mut out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];

                let in_buf = ClapAudioBuffer {
                    data32: in_ptrs.as_mut_ptr(),
                    data64: ptr::null_mut(),
                    channel_count: 2,
                    latency: 0,
                    constant_mask: 0,
                };
                let out_buf = ClapAudioBuffer {
                    data32: out_ptrs.as_mut_ptr(),
                    data64: ptr::null_mut(),
                    channel_count: 2,
                    latency: 0,
                    constant_mask: 0,
                };
                let proc_ctx = ClapProcess {
                    steady_time: offset as i64,
                    frames_count: n as u32,
                    transport: ptr::null(),
                    audio_inputs: &in_buf,
                    audio_outputs: &out_buf,
                    audio_inputs_count: 1,
                    audio_outputs_count: 1,
                    in_events: &in_events,
                    out_events: &out_events,
                };

                let _status = process_fn(plugin, &proc_ctx);
                for i in 0..n {
                    let dl = audio.left[offset + i];
                    let dr = audio.right[offset + i];
                    let wl = if out_l[i].is_finite() { out_l[i] } else { dl };
                    let wr = if out_r[i].is_finite() { out_r[i] } else { dr };
                    audio.left[offset + i] = (dl * (1.0 - wet) + wl * wet).clamp(-1.0, 1.0);
                    audio.right[offset + i] = (dr * (1.0 - wet) + wr * wet).clamp(-1.0, 1.0);
                }
                offset += n;
            }
        }

        if let Some(stop_fn) = (*plugin).stop_processing {
            stop_fn(plugin);
        }
        if let Some(deact_fn) = (*plugin).deactivate {
            deact_fn(plugin);
        }
        if let Some(destroy_fn) = (*plugin).destroy {
            destroy_fn(plugin);
        }
        if let Some(deinit_fn) = (*entry).deinit {
            deinit_fn();
        }

        Ok(plugin_name)
    }
}
