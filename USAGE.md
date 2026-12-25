# vfold on Windows — the no-assumptions guide

You have 4,000 photos. Your 3D reconstruction model accepts maybe 64. `vfold`
picks *which* 64, by choosing the ones that between them best represent the whole
set. It prints their file paths. That's all it does.

Everything below is copy-pasteable into PowerShell.

---

## 1. One-time setup

### 1.1 Build the program

You need Rust, installed with rustup. If `rustup --version` prints an error,
install from <https://rustup.rs> first, then reopen PowerShell. The project is
built with Rust 1.96.0; rustup downloads that version by itself the first time.

```powershell
cd C:\path\to\vfold
cargo build --release
```

Takes a couple of minutes the first time. The program lands at
`C:\path\to\vfold\target\release\vfold.exe`.

### 1.2 What it downloads by itself

`vfold.exe` is one file. You can copy it alone into an empty folder on any
64-bit Windows 10 or 11 and run it: the first run downloads what is missing
(one time, checked, and it says what, how large and under which licence), and
puts it in `.cache` in your user folder, where every other copy of vfold and vsky
finds it too. That is the AI model it
looks at images with (DINOv3, 86 MB), the library that runs it (ONNX Runtime,
13 MB, or 207 MB where an NVIDIA card can be used) and, for videos, ffmpeg
(109 MB) if you have none. What is in `model\` and `runtime\` next to the program is
used first.

To use vfold on a PC without internet, first make the folder complete on one that
has it:

```powershell
C:\path\to\vfold\target\release\vfold.exe --fetch
```

This puts everything into `model\` and `runtime\` next to the program, also what
your PC already has elsewhere. Its last line says whether the folder can be copied.
Copy it whole and the next machine needs no internet. Running vfold once is not
enough for that. `--no-fetch` (or `V_NO_FETCH=1`) forbids downloading.

You can also put the model in place by hand:

```powershell
$dir = "$env:USERPROFILE\.cache\vfold"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$base = "https://huggingface.co/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX/resolve/48988dfe73065df8d6f5ccc0edc7c8bcf307de41"
curl.exe -sSL -o "$dir\model.onnx"      "$base/onnx/model.onnx"
curl.exe -sSL -o "$dir\model.onnx_data" "$base/onnx/model.onnx_data"
Get-ChildItem $dir | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}}
```

You should see **two** files: `model.onnx` (~0.1 MB) and `model.onnx_data`
(~82 MB). **You need both.** The first is just the blueprint; the second holds
the actual weights.

> Use `curl.exe`, not PowerShell's `Invoke-WebRequest`. The `.exe` matters —
> plain `curl` in PowerShell is an alias for `Invoke-WebRequest` and takes
> different arguments.

### 1.3 Make it easy to type

Optional, but saves pain:

```powershell
Set-Alias vfold "C:\path\to\vfold\target\release\vfold.exe"
```

That lasts until you close the window. To make it permanent, add the same line
to your profile (`notepad $PROFILE`). The rest of this guide assumes the alias
exists; if not, just type the full path instead.

---

## 2. Your first run

```powershell
vfold "D:\Photos\MySite" -k 64
```

Two kinds of output appear, and the difference matters:

- **The chosen file paths** go to *stdout* — this is the actual answer.
- **Everything starting with `[vfold]`** goes to *stderr* — progress and
  diagnostics.

They are separated deliberately so you can pipe the answer somewhere without the
chatter coming along:

```powershell
vfold "D:\Photos\MySite" -k 64 > chosen.txt      # only the paths land in the file
```

Or ask for a file directly and still watch the progress on screen:

```powershell
vfold "D:\Photos\MySite" -k 64 --out chosen.txt --json report.json
```

**Quote any path containing spaces.** `D:\My Photos\Site` without quotes will be
read as two separate arguments and fail.

### Video input

Point vfold at a folder of videos (or one video file) instead of photos:

```powershell
vfold "D:\Photos\FlightVideos" -k 60 --out chosen.txt
```

Uses `ffmpeg`/`ffprobe` from PATH or from beside the program, and downloads them
(109 MB, once) when there are none. What
happens: every frame of every clip is scored for sharpness (variance of the
Laplacian — the same `focus` number photos get), the sharpest frame in each
half-second window survives, and those winners are extracted at full resolution
into `<folder>\vfold_frames\` before selection runs on them exactly as on
photos. Extracted frames are named `<clip>_f<frame>_t<seconds>s.jpg` so you can
find the moment in the source clip by eye, and `vfold_frames\frames_index.tsv`
maps every candidate to its clip, frame number, timestamp and sharpness score.

| flag | default | what it does |
|---|---|---|
| `--vfps` | 2 | Sharpness-gate survivors per second of footage. This is candidate density, not the final count — `-k` still decides that. |
| `--frames-dir` | `<input>\vfold_frames` | Where extracted frames and the manifest land. |

Three things to know:

- A folder holding **both** photos and videos uses the photos and ignores the
  videos (it says so). Separate them if you want the videos used.
- Extracted frames carry **no GPS**, so the `spatial` scorecard line is absent —
  selection is appearance-only, and the spatial claim is unverified (same as any
  no-GPS photo set).
- Re-runs reuse frames already extracted (cheap). But if you change `--vfps`,
  frames from the old setting are still in `vfold_frames` and join the candidate
  pool — delete the folder first for a clean slate.
- Variable-frame-rate footage (some phones; DJI clips are constant-rate) gets a
  warning: the sharpness score can belong to the frame one slot away from the
  one extracted. Bounded at ±1 frame, but know it's there.

---

## 3. Reading the output

A healthy run looks roughly like this:

```
[vfold] 482 images in D:\Photos\MySite
[vfold] decoded 482 frames at 448px in 10.3s (10 threads)
[vfold] embedded 482 frames -> 6144-d (4x4 grid x 384) in 240.1s
[vfold] gps         482/482 tagged, site 307x388 m, co-visibility radius
                    p05/median/p95 = 14.0/18.7/22.8 m (1.6x spread) in 0.1s
[vfold] cosine      raw p05/p50/p95 = +0.650/+0.746/+0.830   whitened = -0.173/-0.014/+0.203
[vfold] rectified   p50/p95 = 0.000/0.000  mean nn1 = 0.652  coverage-graph density = 2.5%
[vfold] support gate need >=2 neighbours (corpus median 12): kept 482, rejected 0
[vfold] calibrate   cap 0.172 (0.26x median nn1) -> 70% saturated (target 70%)
[vfold] selected 64 of 482 in 0.01s (1222 gain evaluations vs 30848 naive, saturated 70%)
[vfold] spatial     nearest selected frame: median 11.8 m, p95 19.9 m, worst 27.4 m
                    [random: 14.2 / 48.3]  clearly beats chance
```

### The four lines actually worth checking

**`support gate ... rejected N`** — how many photos were ruled out as unusable
(blurred, pointed at the sky, lens covered). `rejected 0` on clean photos is
correct and expected. If it rejects a large fraction, your photo set has a
problem — look at the filenames it lists.

**`coverage-graph density`** — how interconnected your photos are. Anywhere from
about 2% to 70% is normal; it depends on how much your photos overlap. Below
~1% means the program can barely tell which photos go together, so the selection
is close to arbitrary.

**`saturated 70%`** — should land near 70%. This is auto-tuned; if it lands far
off (say under 30%), see Troubleshooting.

**`spatial ... clearly beats chance`** — only appears when your photos have GPS.
This is the honest scorecard. It compares your selection against picking 64
photos at random. Three possible verdicts:

| verdict | meaning |
|---|---|
| `clearly beats chance` | Good. Selection is genuinely spread over the site. |
| `marginally beats chance` | Weak. Works, but barely. |
| `NO BETTER THAN RANDOM - appearance aliasing likely` | **Bad.** See Troubleshooting. |

Without GPS this line is absent — that isn't an error, there's just nothing to
measure against.

---

## 4. Copy-paste recipes

### Pick 64 photos and put them in a new folder

Most reconstruction programs want a *folder* of images, not a list. This copies
the winners into one:

```powershell
$src = "D:\Photos\MySite"
$dst = "D:\Photos\MySite_64"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
vfold $src -k 64 --out "$env:TEMP\pick.txt" | Out-Null
Get-Content "$env:TEMP\pick.txt" | ForEach-Object { Copy-Item $_ $dst }
"copied $((Get-ChildItem $dst).Count) files to $dst"
```

### Same, without duplicating gigabytes on disk

Hard links point at the same data, so the second "copy" costs nothing. Both
folders must be on the same drive.

```powershell
Get-Content "$env:TEMP\pick.txt" | ForEach-Object {
  New-Item -ItemType HardLink -Path (Join-Path $dst (Split-Path $_ -Leaf)) -Target $_ | Out-Null
}
```

### Keep the original shooting order

`vfold` outputs in the order it chose them (most important first), not in
filename order. If your next tool expects sequential frames:

```powershell
Get-Content "$env:TEMP\pick.txt" | Sort-Object | Set-Content "$env:TEMP\pick_sorted.txt"
```

### Try several budgets and compare

```powershell
foreach ($k in 32,48,64,96) {
  Write-Host "--- k=$k ---"
  vfold "D:\Photos\MySite" -k $k 2>&1 |
    Select-String "saturated |spatial " | Out-Null
}
```

Watch the `saturated` percentage in the `selected` line. If it's near 100% at
k=32, your budget is already enough and more photos add little. If it's still
low at k=96, the scene is bigger than your budget can cover.

### Faster, lower-quality pass for a quick look

```powershell
vfold "D:\Photos\MySite" -k 64 --size 224 --grid 2 --batch 32
```

Roughly 4× faster. `--grid 2` is required at 224 — the pooling grid must divide
the 14×14 patch grid, and the default `--grid 4` does not (the program stops and
says so). Fine for a sanity check; use the default 448 for real work.

### Checking the GPU is actually being used

The `device` line in the output says where the model ran:

```
[vfold] device      CUDA (batch 16, auto)
```

`CUDA` is the fast lane. If it says `CPU` on a machine with an NVIDIA card, a line
above it says why: either which CUDA 12 or cuDNN 9 libraries were not found, or
`CPU (higher rungs unavailable: ...)` with the error CUDA gave. The run still
works on CPU, just ~6× slower.

---

## 5. Every option, and whether you should touch it

### The ones you'll actually use

| flag | default | what it does |
|---|---|---|
| `-k`, `--keep` | 64 | **How many photos to pick.** The main setting. As many as you have, or more, keeps them all. |
| `--no-fold` | | Leave nothing out: list every photo, in name order. Quick, no AI model is run. |
| `-o`, `--out` | — | Also write the list to this file. |
| `--json` | — | Write a detailed report file. Useful for records. |
| `--gps` | auto | `off` disables GPS. Try this if results look wrong on close-up orbits (see below). |
| `--threads` | cores−2 | Fewer threads if you want to keep using your PC. |

### Occasionally useful

| flag | default | when to change |
|---|---|---|
| `--size` | 448 | `224` for ~4× speed at some quality cost. Must be a multiple of 16. |
| `--batch` | 0 (auto) | Auto **probes free VRAM** (via nvidia-smi) and sizes the batch to the card — a 16 GB card maxes out at 64, a 6 GB laptop lands around 25, CPU uses 8 — then **halves itself on out-of-memory** as the safety net. The device line shows the derivation: `CUDA (batch 64, auto from 13.1 GB free VRAM)`. Manual values are only for experiments. |
| `--device` | auto | `auto` tries CUDA where CUDA 12 and cuDNN 9 are found, then CPU. `dml` exists but is opt-in only: the current model export crashes the DirectML provider. `cpu` forces the slow lane. |
| `--overlap` | 8 | Roughly how many photos show the same thing. Raise for very overlapping video frames, lower for sparse handheld sets. |
| `--model` | `model\` next to the program, then `%USERPROFILE%\.cache\vfold\`, then downloaded | If you put the model elsewhere. A file named here is never downloaded. |
| `--fetch` | | Put everything `--device` and video need next to the program, also what this PC already has elsewhere, then stop. Do this before copying the folder to a PC without internet. |
| `--no-fetch` | | Never download; what is missing is an error that says what to put where. |
| `--target-sat` | 0.70 | The auto-tuning target. `0.85` sometimes spreads slightly better. Anything below `0.5` degrades. |

### Leave these alone unless you know why

`--objective`, `--sat-mult`, `--min-neighbours`, `--gps-scale`, `--power`,
`--drop-pcs`, `--sigma-floor`, `--grid`.

Two warnings in particular:

- **`--objective proportional` is deliberately bad.** It exists only to
  reproduce a documented failure (it dumps the entire budget onto whichever area
  you photographed most). Never use it for real work.
- **`--sat-mult` overrides the auto-tuning.** The correct value depends on your
  photo set in a way that isn't guessable; leaving it at `0` lets the program
  work it out. Setting it by hand is how you get a bad result that still looks
  like it worked.

---

## 6. Troubleshooting

| symptom | cause and fix |
|---|---|
| `loading ...model.onnx: ...` at startup | A damaged model. Delete `model.onnx` and `model.onnx_data` from the folder it names and run again: they are downloaded anew. |
| `the download of ... stopped` | No connection, or a broken one. Run again: it goes on where it stopped. Without internet, run `vfold --fetch` on another machine and copy its whole folder. |
| `no images in <dir>` | Wrong folder, or images are in a subfolder. `vfold` does not search subfolders — point it at the folder actually containing the `.jpg` files. |
| `nothing to fold: all 50 images are kept` | You asked for as many photos as there are, or more, so the list holds every one. Lower `-k` to pick fewer. |
| `gate left only N eligible frames for k=...` | Too many photos were rejected as unusable. Usually a genuinely bad photo set. As a last resort `--min-neighbours 1`, but inspect the rejects first. |
| `NO BETTER THAN RANDOM - appearance aliasing likely` | Your scene looks the same everywhere (crops, water, sand, uniform roof) so the program can't tell locations apart by looks. If photos have GPS this should already be handled; if not, GPS is the fix — or accept that a plain evenly-spaced selection is as good here. |
| Rejects lots of photos from a set that looks fine | Check the listed filenames. If they really are fine, your photos may have too little overlap for the default `--overlap 8`; try `--overlap 4`. |
| Very slow | Check the `device` line. On CUDA, 500 photos take ~30 s; on CPU ~3–4 minutes. If it fell back to CPU the parenthesis says why. `--size 224 --grid 2` is a further ~4× cheaper. |
| `NVIDIA driver found, but not cudart64_12.dll...` | The card needs NVIDIA's CUDA 12 and cuDNN 9, which vfold does not download. Install them so that they are on PATH, or put the DLLs next to `vfold.exe`, or use the bundle from §7. |
| `device CPU (higher rungs unavailable...)` on a machine with an NVIDIA GPU | The libraries are there and CUDA still failed; the parenthesis says how. Make sure the NVIDIA driver is current. |
| Out of memory | Lower `--batch` to `4` or `2`. |
| Paths with spaces fail | Quote them: `vfold "D:\My Photos\Site" -k 64`. |
| Want to script it | Exit code `0` = success, `1` = error. `--help` also exits `0`. |

---

## 7. Taking it to another machine (portable bundle)

You don't install vfold on a second machine. Copying `vfold.exe` alone is enough
where there is internet (§1.2). For a machine without it, or to have the GPU
work on one without CUDA 12 and cuDNN 9, copy a folder. On the machine that has
the Rust toolchain, an NVIDIA driver, CUDA and cuDNN installed, run once:

```powershell
cd C:\path\to\vfold
.\package.ps1          # assembles dist\vfold-win64\  (~1.9 GB)
.\package.ps1 -Zip     # ... and zips it for transfer
```

The folder contains vfold.exe, ONNX Runtime, the CUDA runtime and cuDNN DLLs,
ffmpeg, and the model itself. The target machine needs **nothing installed**
— no CUDA toolkit, no cuDNN, no Rust, no internet. Copy the folder anywhere and
run from inside it:

```powershell
.\vfold.exe "D:\Photos\Site" -k 64
```

- NVIDIA GPU present (any VRAM — a 6 GB laptop is fine, batch self-throttles):
  the device line says `CUDA` and 500 photos take ~30 s.
- No NVIDIA GPU: the device line says `CPU` with the reason, and the same
  command completes ~6× slower. Nothing to configure either way.

The one rule: **keep the DLLs, `runtime\` and `model\` in the same folder as the
exe.** That is where it looks first. Move the exe alone and it downloads what it
can again, but not CUDA.

Why 1.9 GB: cuDNN's precompiled GPU kernels (~400 MB) and cuBLAS (~560 MB)
simply are that large, and `cufft64_11.dll` (181 MB) must ride along even
though nothing here uses FFTs — the CUDA provider import-links it, so it fails
to load without it. ONNX Runtime for CUDA is another 310 MB and ffmpeg 190 MB.

## 8. What it does not do

- It does **not** reconstruct anything. It only chooses photos. Feed the result
  to your actual 3D program.
- It does **not** look in subfolders.
- It does **not** modify, move, or delete any of your photos or videos. It only
  reads them. (Video input *adds* files: extracted frames under `vfold_frames`.)
- It does **not** need internet once it has what §1.2 lists.
