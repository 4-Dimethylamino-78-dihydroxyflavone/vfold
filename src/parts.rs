//! What this tool needs beside itself, found or brought: its model, ONNX
//! Runtime, and the Visual C++ runtime ONNX Runtime needs.
//!
//! On Windows ONNX Runtime is not linked in. An executable that links it does
//! not even start where DirectML.dll or the Visual C++ runtime is missing, and
//! it looks for the CUDA half in its own folder only. So it is loaded while
//! running, from runtime/ beside the executable or from the v-tools' cache, and
//! downloaded once when it is in neither. Elsewhere it stays linked in.
//!
//! A process can hold one onnxruntime.dll, and Microsoft publishes a build per
//! kind of device, so the build is chosen before the first session: CUDA only
//! where the CUDA libraries it needs can be loaded, because it is 207 MB and
//! useless without them. The CUDA build runs on the CPU too, so where it is
//! already present the CPU one is not fetched.
//!
//! The same file serves vsky and vfold; change it in both.
#![cfg_attr(not(windows), allow(dead_code))] // archives are for Windows only so far

use crate::fetch::{self, Item};
use std::path::{Path, PathBuf};

const TOOL: &str = env!("CARGO_PKG_NAME");

/// The name given with --device. Read before anything is downloaded.
pub fn device(name: String) -> Result<String, String> {
    match name.as_str() {
        "auto" | "cuda" | "dml" | "directml" | "cpu" => Ok(name),
        _ => Err(format!("unknown --device '{name}' (auto|cuda|dml|cpu)")),
    }
}

/// Whether what is fetched goes beside the executable, and not in the cache.
pub fn portable() -> bool {
    let home = fetch::writable(&fetch::runtime_homes());
    fetch::exe_dir().is_some_and(|d| home.is_ok_and(|h| h.starts_with(d)))
}

/// What --fetch says at its end, given the model it found or brought.
pub fn fetched(model: &Path) -> String {
    let model = std::path::absolute(model).unwrap_or_else(|_| model.to_path_buf());
    match fetch::exe_dir().filter(|d| model.starts_with(d) && portable()) {
        Some(d) => format!("everything is in {}: copied whole, that folder needs no network", d.display()),
        None => format!(
            "everything is on this machine, but not all of it beside the executable, so copying that folder is not enough; model {}",
            model.display()
        ),
    }
}

/// The folder that holds all of `items`, the parts of one model. They are
/// downloaded in the order given, so the file others look for goes last.
/// `asked_for` is --fetch: then it is the first folder that can be written to,
/// with every part in it and checked, whatever the other folders hold.
pub fn model(items: &[Item], asked_for: bool) -> Result<PathBuf, String> {
    let mut homes = fetch::model_homes();
    // Where earlier versions looked, whatever XDG_CACHE_HOME says.
    homes.extend(std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join(TOOL)));
    if asked_for {
        let home = fetch::writable(&homes)?;
        let missing: Vec<Item> = items.iter().filter(|i| !homes.iter().any(|h| fetch::good(i, &h.join(i.name)))).copied().collect();
        if !missing.is_empty() {
            consent(&missing, &home, true)?;
        }
        for i in items {
            let there = home.join(i.name);
            if there.is_file() && !fetch::good(i, &there) {
                std::fs::remove_file(&there).map_err(|e| format!("{}: {e}", there.display()))?;
            }
            fetch::gather(i, &homes)?;
        }
        return Ok(home);
    }
    if let Some(h) = homes.iter().find(|h| items.iter().all(|i| h.join(i.name).is_file())) {
        return Ok(h.clone());
    }
    let home = into(&homes)?;
    let missing: Vec<Item> = items.iter().filter(|i| !home.join(i.name).is_file()).copied().collect();
    consent(&missing, &home, false)?;
    for i in &missing {
        fetch::get(i, &home)?;
    }
    Ok(home)
}

/// Where something missing goes: the first of `shared_first` that can be
/// written to. Nothing is created when it will not be fetched.
fn into(homes: &[PathBuf]) -> Result<PathBuf, String> {
    let homes = shared_first(homes, fetch::exe_dir().as_deref());
    match homes.first() {
        Some(h) if !fetch::allowed() => Ok(h.clone()),
        _ => fetch::writable(&homes),
    }
}

/// `homes` with the user's cache before the folder of the executable. Things
/// are looked for beside the executable first, but a run that brings one puts
/// it where every other copy of the tools finds it too: kept beside each, the
/// same 207 MB came again for every folder a copy stood in. --fetch does not
/// come here with a choice: it fills the folder of the executable.
fn shared_first(homes: &[PathBuf], exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let (beside, shared): (Vec<PathBuf>, Vec<PathBuf>) = homes.iter().cloned().partition(|h| exe_dir.is_some_and(|d| h.starts_with(d)));
    shared.into_iter().chain(beside).collect()
}

fn consent(items: &[Item], home: &Path, asked_for: bool) -> Result<(), String> {
    fetch::consent(items, home, asked_for).map_err(|e| {
        let whole = format!("\n  or run {TOOL} --fetch where there is a network, and copy the whole folder it is in");
        e + if fetch::allowed() { "" } else { &whole }
    })
}

/// A published archive, and what is taken out of it.
pub struct Package {
    pub item: Item,
    /// Its folder in the runtime home.
    pub folder: &'static str,
    pub members: &'static [&'static str],
    /// Two path parts below the folder, there only when it is whole.
    pub proof: [&'static str; 2],
}

/// Where an unpacked folder counts. --fetch makes one folder whole, so for it
/// only the one it writes to does, whatever this machine holds elsewhere.
fn homes(asked_for: bool) -> Result<Vec<PathBuf>, String> {
    let all = fetch::runtime_homes();
    Ok(if asked_for { vec![fetch::writable(&all)?] } else { all })
}

/// The unpacked folder of `p`, downloaded when it is nowhere.
pub fn package(p: &Package, asked_for: bool) -> Result<PathBuf, String> {
    let homes = homes(asked_for)?;
    if let Some(d) = unpacked(p, &homes) {
        return Ok(d);
    }
    // An archive put there by hand is unpacked without asking the network.
    let all = fetch::runtime_homes();
    let home = match all.iter().find(|h| fetch::good(&p.item, &h.join(p.item.name))) {
        Some(h) if !asked_for => h.clone(),
        Some(_) => {
            fetch::gather(&p.item, &all)?;
            homes[0].clone()
        }
        None => {
            let h = into(&homes)?;
            consent(&[p.item], &h, asked_for)?;
            h
        }
    };
    fetch::unpack(&p.item, &home, p.folder, p.members, 1, &p.proof.join("/"))
}

fn unpacked(p: &Package, homes: &[PathBuf]) -> Option<PathBuf> {
    homes.iter().map(|h| h.join(p.folder)).find(|d| d.join(p.proof[0]).join(p.proof[1]).is_file())
}

/// ONNX Runtime, ready to be started.
pub struct Onnx {
    /// Whether --device auto has a CUDA rung to try.
    pub cuda: bool,
    #[cfg(windows)]
    dir: PathBuf,
    /// Where the Visual C++ runtime is looked for and written out.
    #[cfg(windows)]
    homes: Vec<PathBuf>,
}

#[cfg(not(windows))]
pub fn onnx(_device: &str, _asked_for: bool) -> Result<Onnx, String> {
    Ok(Onnx { cuda: true })
}

#[cfg(not(windows))]
impl Onnx {
    pub fn start(&self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(windows)]
pub use windows::onnx;

#[cfg(windows)]
mod windows {
    use super::*;
    use std::fs;
    use std::time::Duration;

    /// The Visual C++ runtime build.rs found: VERSION and DLLS, empty if none.
    mod vcruntime {
        include!(concat!(env!("OUT_DIR"), "/vcruntime.rs"));
    }

    const MIT: &str = "MIT, Microsoft";

    const CPU: Package = Package {
        item: Item {
            what: "ONNX Runtime 1.24.4",
            name: "onnxruntime-1.24.4-cp311-cp311-win_amd64.whl",
            url: "https://files.pythonhosted.org/packages/dd/59/8febe015f391aa1757fa5ba82c759ea4b6c14ef970132efb5e316665ba61/onnxruntime-1.24.4-cp311-cp311-win_amd64.whl",
            bytes: 12_594_863,
            sha256: "b43b63eb24a2bc8fc77a09be67587a570967a412cccb837b6245ccb546691153",
            licence: MIT,
        },
        folder: "onnxruntime-1.24.4-cpu",
        members: &[
            "onnxruntime/capi/onnxruntime.dll",
            "onnxruntime/capi/onnxruntime_providers_shared.dll",
            "onnxruntime/LICENSE",
            "onnxruntime/ThirdPartyNotices.txt",
        ],
        proof: ["capi", "onnxruntime.dll"],
    };

    const DML: Package = Package {
        item: Item {
            what: "ONNX Runtime 1.24.4 for DirectML",
            name: "onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl",
            url: "https://files.pythonhosted.org/packages/be/90/99566dc6398028e7691a5b12720fd85f757a0901818b84599d28abb3f085/onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl",
            bytes: 25_106_000,
            sha256: "96642a787e5a6f33bf043521c0f06eb1eb663f6b830e5862a2026d03f9c90543",
            licence: MIT,
        },
        folder: "onnxruntime-1.24.4-dml",
        members: &[
            "onnxruntime/capi/onnxruntime.dll",
            "onnxruntime/capi/onnxruntime_providers_shared.dll",
            "onnxruntime/capi/DirectML.dll",
            "onnxruntime/LICENSE",
            "onnxruntime/ThirdPartyNotices.txt",
        ],
        proof: ["capi", "DirectML.dll"],
    };

    const CUDA: Package = Package {
        item: Item {
            what: "ONNX Runtime 1.24.4 for CUDA 12",
            name: "onnxruntime_gpu-1.24.4-cp311-cp311-win_amd64.whl",
            url: "https://files.pythonhosted.org/packages/d2/07/036825cbe30f91ea8574a18a759beccd0ea31b7b71e17f6a9ee9304b51d2/onnxruntime_gpu-1.24.4-cp311-cp311-win_amd64.whl",
            bytes: 207_193_563,
            sha256: "1a799a16e5f1ff4d6a9e5f72d750849ab0fe534da8d323ae4a5d8d8bb7daeca8",
            licence: MIT,
        },
        folder: "onnxruntime-1.24.4-cuda",
        members: &[
            "onnxruntime/capi/onnxruntime.dll",
            "onnxruntime/capi/onnxruntime_providers_shared.dll",
            "onnxruntime/capi/onnxruntime_providers_cuda.dll",
            "onnxruntime/LICENSE",
            "onnxruntime/ThirdPartyNotices.txt",
        ],
        proof: ["capi", "onnxruntime_providers_cuda.dll"],
    };

    /// What the CUDA build needs from NVIDIA's CUDA 12 and cuDNN 9: the import
    /// table of onnxruntime_providers_cuda.dll, and what that needs in turn.
    const CUDA_LIBS: [&str; 5] =
        ["cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "cudnn64_9.dll"];

    /// Load by full path, or by name the way Windows looks: beside the
    /// executable, System32, PATH. It stays loaded, for whoever asks next.
    fn load(p: impl AsRef<Path>) -> Result<(), String> {
        ort::util::preload_dylib(p.as_ref()).map_err(|e| format!("cannot load {}: {e}", p.as_ref().display()))
    }

    fn cuda_missing() -> Vec<&'static str> {
        ["nvcuda.dll"].into_iter().chain(CUDA_LIBS).filter(|l| load(l).is_err()).collect()
    }

    /// Choose the build for --device `device`, and bring it when it is nowhere.
    /// What --device cuda lacks is said here, before anything is downloaded.
    pub fn onnx(device: &str, asked_for: bool) -> Result<Onnx, String> {
        let homes = homes(asked_for)?;
        let cpu = || package(if unpacked(&CPU, &homes).is_none() && unpacked(&CUDA, &homes).is_some() { &CUDA } else { &CPU }, asked_for);
        let (dir, cuda) = match device {
            "cpu" => (cpu()?, false),
            "dml" | "directml" => (package(&DML, asked_for)?, false),
            "cuda" => {
                let gone = cuda_missing();
                if !gone.is_empty() {
                    return Err(format!(
                        "--device cuda needs an NVIDIA driver, CUDA 12 and cuDNN 9, and these libraries do not load: {}. \
                         Put them on PATH or beside the executable, or use --device cpu",
                        gone.join(", ")
                    ));
                }
                (package(&CUDA, asked_for)?, true)
            }
            // auto: `device` let no other name through
            _ => match cuda_missing() {
                gone if gone.contains(&"nvcuda.dll") => (cpu()?, false), // no NVIDIA driver: nothing to explain
                gone if !gone.is_empty() => {
                    eprintln!(
                        "[{TOOL}] NVIDIA driver found, but not {} (CUDA 12 and cuDNN 9), on PATH or beside the executable: using the CPU",
                        gone.join(", ")
                    );
                    (cpu()?, false)
                }
                _ => match package(&CUDA, asked_for) {
                    Ok(d) => (d, true),
                    Err(e) if asked_for => return Err(e),
                    Err(e) => {
                        eprintln!("[{TOOL}] using the CPU, without ONNX Runtime for CUDA: {e}");
                        (cpu()?, false)
                    }
                },
            },
        };
        Ok(Onnx { cuda, dir, homes })
    }

    impl Onnx {
        /// Load it into this process. Comes before any other use of `ort`.
        pub fn start(&self) -> Result<(), String> {
            if vcruntime::DLLS.is_empty() {
                eprintln!(
                    "[{TOOL}] built without the Visual C++ runtime inside: using this machine's. If it stops here, \
                     install https://aka.ms/vs/17/release/vc_redist.x64.exe"
                );
            }
            // Before ONNX Runtime and by full path: Windows then gives it these,
            // and not the older copies a machine may have (a msvcp140.dll
            // before 14.40 crashes it).
            for p in visual_c(&self.homes)? {
                load(p)?;
            }
            let dir = self.dir.join("capi");
            let directml = dir.join("DirectML.dll");
            if directml.is_file() {
                load(directml)?; // System32 has one too, years older
            }
            ort::init_from(dir.join("onnxruntime.dll")).map_err(|e| e.to_string())?.commit();
            Ok(())
        }
    }

    /// The Visual C++ runtime, written out of the executable when not yet there.
    fn visual_c(homes: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
        if vcruntime::DLLS.is_empty() {
            return Ok(Vec::new());
        }
        let folder = format!("vcruntime-{}", vcruntime::VERSION);
        let whole = |d: &PathBuf| vcruntime::DLLS.iter().all(|(n, b)| same(&d.join(n), b));
        let dir = match homes.iter().map(|h| h.join(&folder)).find(whole) {
            Some(d) => d,
            None => {
                let d = fetch::writable(homes)?.join(&folder);
                fs::create_dir_all(&d).map_err(|e| format!("cannot make {}: {e}", d.display()))?;
                for (n, b) in vcruntime::DLLS {
                    put(&d.join(n), b)?;
                }
                d
            }
        };
        Ok(vcruntime::DLLS.iter().map(|(n, _)| dir.join(n)).collect())
    }

    fn same(p: &Path, bytes: &[u8]) -> bool {
        fs::read(p).is_ok_and(|b| b == bytes)
    }

    /// Write a file so that it is whole or absent, with other runs doing the
    /// same: one that already loaded it keeps it from being replaced, and by
    /// then it is the file wanted.
    pub(super) fn put(dst: &Path, bytes: &[u8]) -> Result<(), String> {
        let tmp = dst.with_extension(format!("{}.part", std::process::id()));
        fs::write(&tmp, bytes).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        let mut last = String::new();
        for wait in [0, 100, 400, 1500] {
            std::thread::sleep(Duration::from_millis(wait));
            match fs::rename(&tmp, dst) {
                Ok(()) => return Ok(()),
                Err(e) => last = e.to_string(),
            }
            if same(dst, bytes) {
                let _ = fs::remove_file(&tmp);
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp);
        Err(format!("cannot write {}: {last}", dst.display()))
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::{device, shared_first, windows::put};
    use std::path::{Path, PathBuf};

    #[test]
    fn only_known_devices_are_let_through() {
        for d in ["auto", "cuda", "dml", "directml", "cpu"] {
            assert_eq!(device(d.into()).unwrap(), d);
        }
        assert!(device("foo".into()).unwrap_err().contains("auto|cuda|dml|cpu"));
    }

    #[test]
    fn what_a_run_downloads_is_shared_between_copies() {
        let (beside, cache) = (PathBuf::from("D:/tool/runtime"), PathBuf::from("C:/me/.cache/v-tools"));
        let homes = [beside.clone(), cache.clone()];
        assert_eq!(shared_first(&homes, Some(Path::new("D:/tool"))), [cache, beside.clone()]);
        // --fetch gives the one folder it fills, and gets that one.
        assert_eq!(shared_first(&homes[..1], Some(Path::new("D:/tool"))), [beside]);
    }

    #[test]
    fn a_file_in_use_is_kept_when_it_is_the_one_wanted() {
        use std::os::windows::fs::OpenOptionsExt;
        let p = std::env::temp_dir().join(format!("{}-put-{}.dll", super::TOOL, std::process::id()));
        put(&p, b"one").unwrap();
        put(&p, b"two").unwrap(); // an older one is replaced
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        // Shared for reading only, as Windows holds a loaded DLL.
        let held = std::fs::OpenOptions::new().read(true).share_mode(1).open(&p).unwrap();
        put(&p, b"two").unwrap();
        assert!(put(&p, b"six").is_err());
        drop(held);
        std::fs::remove_file(&p).unwrap();
    }
}
