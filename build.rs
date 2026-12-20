//! Puts the Visual C++ runtime inside the executable (Windows only).
//!
//! The executable itself needs none (.cargo/config.toml links it in), but the
//! onnxruntime.dll it loads does, in version 14.40 or newer, and a clean
//! Windows has no copy or an older one. The four DLLs are Microsoft's to
//! redistribute and come with the build tools; src/parts.rs writes them out.
//! Where they are not found the build goes on, and relies on the machine's.
//!
//! The same file serves vsky and vfold; change it in both.

use std::path::{Path, PathBuf};
use std::{env, fs};

/// In the order they have to be loaded.
const DLLS: [&str; 4] = ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VCToolsRedistDir");
    let is = |k: &str, v: &str| env::var(k).is_ok_and(|x| x == v);
    let wanted = is("CARGO_CFG_TARGET_OS", "windows") && is("CARGO_CFG_TARGET_ARCH", "x86_64");
    let found = if wanted { find() } else { None };
    if wanted && found.is_none() {
        println!(
            "cargo:warning=no Visual C++ redistributable files (VC\\Redist\\MSVC\\*\\x64\\Microsoft.VC143.CRT) found: \
             the executable will need the Visual C++ runtime installed wherever it runs"
        );
    }
    let (version, dir) = found.unwrap_or_default();
    let list: String = DLLS
        .iter()
        .filter(|_| !version.is_empty())
        .map(|n| format!("    ({n:?}, include_bytes!({:?})),\n", dir.join(n).display().to_string()))
        .collect();
    let code = format!("pub const VERSION: &str = {version:?};\npub const DLLS: &[(&str, &[u8])] = &[\n{list}];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR")).join("vcruntime.rs");
    fs::write(&out, code).expect("OUT_DIR can be written to");
}

/// The newest redistributable folder and its version: VC143 where there is one.
fn find() -> Option<(String, PathBuf)> {
    if let Some(d) = env::var_os("VCToolsRedistDir") {
        if let Some((_, v, d)) = usable(Path::new(&d)) {
            return Some((v, d));
        }
    }
    let mut installs = Vec::new();
    for root in ["ProgramFiles(x86)", "ProgramFiles"].iter().filter_map(env::var_os).map(|r| PathBuf::from(r).join("Microsoft Visual Studio")) {
        // <root>\<year>\<edition>, and whatever the installer knows elsewhere.
        installs.extend(folders(&root).iter().flat_map(|y| folders(y)));
        let asked = std::process::Command::new(root.join("Installer").join("vswhere.exe"))
            .args(["-products", "*", "-property", "installationPath"])
            .output();
        if let Ok(o) = asked {
            installs.extend(String::from_utf8_lossy(&o.stdout).lines().map(|l| PathBuf::from(l.trim())));
        }
    }
    installs
        .iter()
        .flat_map(|i| folders(&i.join("VC").join("Redist").join("MSVC")))
        .filter_map(|d| usable(&d))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, v, d)| (v, d))
}

fn folders(d: &Path) -> Vec<PathBuf> {
    fs::read_dir(d).map(|r| r.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()).unwrap_or_default()
}

/// `...\MSVC\<version>` when it holds all four DLLs in 14.40 or newer, with
/// what it is ranked by.
fn usable(dir: &Path) -> Option<((bool, Vec<u32>), String, PathBuf)> {
    let version = dir.file_name()?.to_str()?.to_string();
    let n: Vec<u32> = version.split('.').map(|p| p.parse().ok()).collect::<Option<_>>()?;
    if n < vec![14, 40] {
        return None;
    }
    folders(&dir.join("x64"))
        .into_iter()
        .filter(|d| d.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.starts_with("Microsoft.VC14") && f.ends_with(".CRT")))
        .find(|d| DLLS.iter().all(|f| d.join(f).is_file()))
        .map(|d| ((d.ends_with("Microsoft.VC143.CRT"), n), version, d))
}
