<div align="center">

<p>
<img src="https://github.com/user-attachments/assets/2fe5738a-d34c-4420-9364-17fec987bbad#gh-light-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
<img src="https://github.com/user-attachments/assets/b18c4309-efbd-43f7-a28c-4ebd32185749#gh-dark-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
</p>

<a href="https://rsabathier.com/">Remy Sabathier</a><sup>1,3</sup>,&nbsp;
<a href="https://d-novotny.github.io/">David Novotny</a><sup>2</sup>,&nbsp;
<a href="https://geometry.cs.ucl.ac.uk/">Niloy J. Mitra</a><sup>3</sup>,&nbsp;
<a href="https://tmonnier.com/">Tom Monnier</a><sup>1</sup>
<br>
<sup>1</sup>Meta Reality Labs&emsp;<sup>2</sup>SpAItial&emsp;<sup>3</sup>University College London

<a href="https://arxiv.org/abs/2612.29558"><img src="https://github.com/user-attachments/assets/70ec13d8-c054-4f5b-8b00-3df21f5aef7c" alt="arXiv"></a>
<a href="https://actionmeshv2.rsabathier.com/"><img src="https://github.com/user-attachments/assets/89823905-77a6-43aa-982d-3d38e1793d51" alt="Project Page"></a>
<a href="https://huggingface.co/spaces/facebook/ActionMeshV2"><img src="https://github.com/user-attachments/assets/1ba4c794-5120-4062-bb2c-f63617524380" alt="Demo"></a>

</div>

https://github.com/user-attachments/assets/80dd00be-aa39-430b-8687-d7d6345293f9

## TouchDesigner Native POPs Integration (`TD/v1.toe`)

<p align="center">
  <img src="docs/preview.png" alt="ActionMeshV2 3D Gaussians POP integration" width="48%">
  <img src="docs/preview_mesh.png" alt="ActionMeshV2 Shaded Mesh POP integration" width="48%">
</p>

This fork adds a **100% GPU-native, cross-machine portable TouchDesigner 2025+ POP (Point Operator)** integration inside [`TD/v1.toe`](TD/v1.toe) (`/project1/ActionMeshV2`) that runs ActionMeshV2's 128-node deformation model in real time on both **3D Gaussians (`.ply`)** and **triangulated shaded meshes (`.ply`/`.obj`)**, plus live **Video → 3D POP reconstruction** and **60 FPS video-driven node animation**.

### Architecture (`/project1/ActionMeshV2`)

| Sub-COMP | Core Operators | Role |
|---|---|---|
| `video_input/` | `moviefileinTOP` + `movie_video_ref0` (Frame-0 reference) + `gridPOP` (`192×192`) → `glslPOP` (24-tap Teddy EDT) → `deletePOP` (`Color(3) < 0.05`) + `ai_reconstruct_bridge` | Loads **4 ready-to-play 3D Gaussian Splatting examples** (`camel_ref`, `robot_dance_ref`, `jellyfish_gs`, `mech_gs`), 2 Mesh examples (`kangaroo_ref`, `alien_ref`), or any custom `.mp4`/folder. Auto-segments RGBA alpha sequences and opaque `.mp4` videos (4-corner background distance) into a **24-tap 3-ring Euclidean Distance Field + Teddy ellipsoidal 3D volume** with closed silhouette rim and GPU-native `deletePOP` background culling. Syncs 3D assets/nodes automatically and bridges async CUDA AI inference (`--low_vram`). |
| `nodes_rig/` | `scriptTOP` (`128×6` `rgba32float`) → `toptoPOP` → `proximityPOP` | Loads real `nodes.npz` (`positions`, `rotations`) with ActionMeshV2 Gaussian temporal smoothing (`Temposmooth`) and computes **smooth per-node 3D velocity + speed in row 5**, runs procedural demo modes (`walk_wave`, `twist_dance`, `jump_squash`, `noise_flow`), or tracks live video silhouette moments at 60 FPS (`live_drive`). Builds a live 128-point POP rig and ARAP-style tether graph. |
| `pop_deformer/` | `pointfileinPOP` (3DGS) + `fileinPOP` (Mesh) → `switchPOP` → `attributePOP` (`Vel`) + `script_geodesic_skin` (`sGeodesic`) → `glslPOP` → `normalPOP` | Auto-detects `.ply` headers (`f_dc_0` 3D Gaussians vs triangulated meshes). Computes **exact UV-seam-welded Geodesic k-NN Skinning** on triangulated meshes (`geodesic_skin_mod` multi-source Dijkstra, disk-cached, eliminating foot-to-tail / limb-to-body cross-bleeding while matching Meta's `MeshDeformation`), plus **per-point 3D motion velocity (`Vel`)** from `sNodes` row 5, motion-reactive POP FX, 5 color/texture modes, and GPU normals (`normalPOP`). |
| `pop_fx/` | `deletePOP` (density) + `glslPOP` (motion emit mask) → `particlePOP` → `noisePOP` → `glslPOP` (age fade) + `trailPOP` (`PartId`) + `proximityPOP` + Texture/Sprite Bank | Real-time GPU POPs FX engine: controls POP quantity (`Popdensity`), **emits GPU particles strictly from moving limbs/parts** (`Motionthresh`, `Motionvelmult`, `Burstforce`, up to `100k` particles), generates `PartId`-matched **3D motion ribbons (`trailPOP`)**, adaptive **neural plexus webs (`proximityPOP`)**, procedural 4D plasma/cyber/thermal/custom textures, and 4 GPU particle sprite shapes (`soft_glow`, `crisp_dot`, `ring_halo`, `diamond_spark`). |
| `visualizer/` | `geometryCOMP` (asset, video recon, particles, trails, plexus, nodes, tethers, floor) + `cam_rig_state` → `renderTOP` → `bloomTOP` + `feedbackTOP` + PiP | Real-time `1280×720` `rgba16float` 3-point studio preview (`light_key` + `light_rim` + `light_fill`), additive depth-safe particle/ribbon/plexus layers, HDR bloom (`Glowamount`), 2D motion feedback (`Feedbacktrail`), full spherical 3D orbit/dolly/pan `cameraCOMP`, `4x` AA, and synced PiP output to `/project1/ActionMeshV2_Preview`. |
| `ActionMeshV2_UI` | ProSlate Dark Studio `containerCOMP` (`1440×860`) + `parameterCOMP` + `performCHOP` HUD + `windowCOMP` (`win_studio`) | Interactive dark-mode DAW-grade Control Studio UI (`/project1/ActionMeshV2_UI`, launchable via **`Open POPs Control UI`**). Features 5 one-click FX presets (`Studio Clean`, `Motion Sparks`, `Flow Ribbons`, `Cyber Plexus`, `Shatter Storm`), live FPS/VRAM/POPs telemetry HUD, **TouchDesigner-native 3-button + mouse-wheel 3D camera viewport (LMB Orbit, MMB/Wheel Zoom, RMB Pan, Double-Click Home)**, quick source & transport bar, and 6 tabbed GPU parameter decks (`POPs FX`, `Particles`, `Textures`, `Motion`, `Video/AI`, `Display`). |

### Exact GPU Deformation Formula (`glslPOP`)

Matching `actionmeshv2/representations/mesh/deformation.py`:

```glsl
// Gaussian weights over the uKnn nearest deformation nodes
bw = max(maxSq / (uSharpness * uSharpness), 1e-8);
w_j = exp(-(d_j^2 - minSq) / (2.0 * bw));
posed = sum_j (w_j / sum_w) * (R_j * (x - g_j) + p_j);
```

### Ready-to-Play 3D Gaussian Splatting Library (Bundled in `assets/`)

All 4 animated **3D Gaussian Splatting (`.ply` + 128-node `nodes.npz`)** pointcloud examples work **immediately out of the box** on any machine (1-click in the ProSlate UI bottom bar: `CAMEL GS`, `ROBOT GS`, `JELLY GS`, `MECH GS`):

<p align="center">
  <img src="docs/td_gs_jellyfish.png" alt="Bioluminescent Jellyfish 3D Gaussian Splatting (65,200 Gaussians) in TD POPs" width="32%">
  <img src="docs/td_gs_mech.png" alt="Brushed Titanium Mech 3D Gaussian Splatting (65,536 Gaussians) in TD POPs" width="32%">
  <img src="docs/td_gs_robot_dance.png" alt="Meta Robot Dance 3D Gaussian Splatting (65,459 Gaussians) in TD POPs" width="32%">
</p>

- **`camel_ref`** (`assets/camel.ply`, `65,488` Gaussians, 90f)
- **`robot_dance_ref`** (`assets/robot_dance_gs.ply` + `assets/robot_dance_gs_nodes.npz`, `65,459` Gaussians, 91f)
- **`jellyfish_gs`** (`assets/jellyfish_gs.ply` + `assets/jellyfish_gs_nodes.npz`, `65,200` Gaussians, 24f PBR `Video → 4D`, `125.2 s` on RTX 4090)
- **`mech_gs`** (`assets/mech_gs.ply` + `assets/mech_gs_nodes.npz`, `65,536` Gaussians, 24f PBR `Video → 4D`, `125.0 s` on RTX 4090)

### ProSlate POPs FX Control Studio (`/project1/ActionMeshV2_UI`)

<p align="center">
  <img src="docs/td_proslate_ui.png" alt="ActionMeshV2 ProSlate Dark-Mode POPs FX Control Studio UI in TouchDesigner" width="96%">
</p>
<p align="center">
  <img src="docs/td_fx_motion_sparks.png" alt="Motion Sparks GPU Particle Emission from Moving Limbs" width="48%">
  <img src="docs/td_fx_flowing_ribbons.png" alt="3D GPU Flowing Motion Ribbons via trailPOP PartId Matching" width="48%">
</p>
<p align="center">
  <img src="docs/td_fx_cyber_plexus.png" alt="Cyber Plexus + Ring Halo Particle Sprites + Density Control" width="48%">
  <img src="docs/td_fx_shatter_storm.png" alt="Motion Shatter Storm + 4D Procedural Plasma + Vortex Swirl" width="48%">
</p>

Click **`Open POPs Control UI`** on `/project1/ActionMeshV2` (or right-click `/project1/ActionMeshV2_UI` → *View...*) to launch the interactive **ProSlate Control Studio** (`1440×860` floating window at 60 FPS):
- **5 One-Click Presets:** `Studio Clean`, `Motion Sparks`, `Flow Ribbons`, `Cyber Plexus`, `Shatter Storm`
- **Motion-Driven Interaction:** Real 3D node velocity (`sNodes` row 5 → per-vertex GPU `Vel`) drives particle emission thresholds, inherited limb velocity, velocity-reactive surface shatter/noise/swirl, and thermal heatmaps
- **Interactive 3D Viewport (TouchDesigner-native mouse controls):**
  - **Left Drag (LMB):** 360° Orbit / Tumble (Azimuth + Elevation `-82°..+82°`)
  - **Middle Drag (MMB) / Mouse Wheel:** Smooth Dolly & Step Zoom (`0.65..18.0`)
  - **Right Drag (RMB):** Screen-Space Pan / Truck along exact camera Right & Up axes
  - **Double-Click LMB / `HOME CAM` / `Resetcam`:** Reset camera to default studio framing, plus live FPS / VRAM / POPs / Particles telemetry HUD

### Custom Parameters (`/project1/ActionMeshV2`)

- **ActionMesh**: `Assetmode` (`camel_ply` / `mesh_proc` / `custom_file`), `Assetfile` (supports relative paths), `Nodesfile` (`nodes.npz`), `Motionmode` (`walk_wave`, `twist_dance`, `jump_squash`, `noise_flow`, `npz_file`), `Isgaussian` (reactive `.ply` 3DGS vs mesh auto-detector), `Reload`, **`Openui`** (`Open POPs Control UI`)
- **Motion**: `Play`, `Speed`, `Frame`, `Knn` (default `6`), `Sharpness` (default `3.0`), `Deformstrength`, `Temposmooth` (default `0.25`: ActionMeshV2 Gaussian temporal smoothing on 128-node trajectories, keeping frame 0 exact), `Strictfit` (default `On`: mathematically verifies that `nodes.npz` rest pose fits the active 3D surface and blocks mismatched rigs from tearing/exploding the geometry)
- **Procedural**: `Noiseamp`, `Noisefreq`, `Twistamp` (live procedural offsets injected directly onto the 128 nodes)
- **POPs FX**: `Popdensity` (`0.05..1.0` live POP quantity), `Fxnoiseamp`, `Fxnoisefreq`, `Fxnoisespeed`, `Fxexplode` (motion-velocity shatter), `Fxswirl`, `Motionfxreact`, `Perspfix` (perspective floor-level compensator), `Showplexus`, `Plexusdist`, `Plexusmaxlines`
- **Particles**: `Enableparticles`, `Maxparticles` (up to `100,000`), `Emitrate`, `Motionthresh` (emit strictly from moving body parts), `Motionvelmult`, `Burstforce`, `Partlife`, `Partdrag`, `Partgravity`, `Partturb`, `Partsize`, `Showtrails` (`PartId`-matched 3D motion ribbons), `Traillength`, `Resetparticles`
- **Textures**: `Texsource` (`video_frame0` / `proc_plasma` / `proc_cyber` / `proc_thermal` / `custom_file`), `Texfile`, `Texscale`, `Texmix`, `Spriteshape` (`soft_glow` / `crisp_dot` / `ring_halo` / `diamond_spark`), `Glowamount` (HDR `bloomTOP`), `Feedbacktrail` (2D motion feedback)
- **Display**: `Shownodes`, `Showtethers`, `Pointsize`, `Camdist`, `Camorbit`, `Resetcam` (`Home / Reset Camera`), `Rendermode` (`auto` / `shaded_mesh` / `wireframe` / `points`), `Colormode` (`video_project` / `motion_heat` / `cyber_iridescent` / `custom_texture` / `clay_studio`)
- **Video**:
  - `Videosource`: **4 bundled 3D Gaussian Splatting pointclouds** (`camel_ref`, `robot_dance_ref`, `jellyfish_gs`, `mech_gs`), 2 Mesh examples (`kangaroo_ref`, `alien_ref`), or `custom_video` (any `.mp4`/`.mov`/frame folder in `Videofile`)
  - `Videomode`: `ref_overlay` (3D asset + 128 nodes + synced PiP), `live_drive` (60 FPS video-driven 128-node motion via image moments), or `video_reconstruct` (live GPU Video → 3D POP volumetric reconstruction, works on both alpha-masked and opaque `.mp4` videos)
  - `Autovideosync`: automatically keeps the 3D scene & `nodes.npz` synchronized when switching `Videosource` / `Videofile`
  - `Airep` (`auto` / `mesh` / `gaussians`), `Lowvram` (default `On`, TD-safe VRAM offloading), `Videopip`, `Reconstructdepth`, `Maskthreshold`
  - **`Install CUDA Environment` (`Setupcuda`)**: checks `.venv-cuda` (`torch`, `cuda`, `diso`, `gsplat.csrc`) or launches `run_actionmeshv2.ps1 -Mode setup` in a PowerShell window directly from TouchDesigner
  - **`Run ActionMeshV2 AI (CUDA)` (`Reconstructai`)** + **`Cancel Running AI` (`Cancelai`)**: runs `inference/video_to_4d.py` asynchronously with live elapsed-time logging (`output/<tag>/inference.log`) and auto-loads the resulting `nodes.npz` + matched `rest.ply` / `frame_000.ply` into TouchDesigner

### Installing the CUDA Environment & Generating Real `nodes.npz` (Windows)

Zero hardcoded paths: clone this repository anywhere on Windows, open [`TD/v1.toe`](TD/v1.toe) in TouchDesigner 2025+, and it runs immediately out of the box.

To enable real Meta AI inference, click **`Install CUDA Environment`** on the `Video` tab of `/project1/ActionMeshV2`, or run [`run_actionmeshv2.ps1`](run_actionmeshv2.ps1) in PowerShell (auto-detects your installed CUDA Toolkit `12.4`/`12.6`/`12.8`/`13.0`, NVIDIA GPU compute capability, and VS 2022+ Build Tools via `vswhere.exe`):

```powershell
# 1. Auto-detect CUDA + VS 2022+, install PyTorch + deps, and compile diso & gsplat into .venv-cuda
.\run_actionmeshv2.ps1 -Mode setup

# 2. Run real Meta inference on any of the 4 official examples
.\run_actionmeshv2.ps1 -Mode kangaroo -LowVram      # {Video + 3D} -> 4D Mesh (~24s on RTX 4090)
.\run_actionmeshv2.ps1 -Mode alien -LowVram         # Video -> 4D Mesh (~1m on RTX 4090)
.\run_actionmeshv2.ps1 -Mode camel -LowVram         # {Video + 3D} -> 4D 3D Gaussians
.\run_actionmeshv2.ps1 -Mode robot_dance            # Video -> 4D 3D Gaussians (~2m27s on RTX 4090)

# 3. Run on a custom opaque .mp4 or frame folder
.\run_actionmeshv2.ps1 -Mode custom -InputPath my_video.mp4 -Representation mesh -OutputPath output\custom_my_video -LowVram
```

Then simply select the matching `Videosource` (or `Videofile`) in TouchDesigner — with `Autovideosync` enabled, it automatically detects and loads `output/<tag>/nodes.npz` and the corresponding 3D asset (or click **`Run ActionMeshV2 AI (CUDA)`** right inside TD).

### Verified Windows Benchmarks & Troubleshooting (RTX 4090 / CUDA 13.0)

All fixes below are automated by [`run_actionmeshv2.ps1`](run_actionmeshv2.ps1) and [`TD/v1.toe`](TD/v1.toe):

1. **Always keep `Low VRAM Mode` (`--low_vram`) enabled while TouchDesigner is open:** Running `Video → 4D` 3D Gaussians (`robot_dance_ref`) without `--low_vram` overflows 24 GB VRAM into WDDM shared memory (`5.19 s/it` → `CUDA driver error: device not ready`). With `--low_vram`, it stays inside fast GPU VRAM — running **3.5× faster** (`147.0 s` total for 91 frames) with zero crashes, and also supports 12–16 GB GPUs.
2. **Match PyTorch CUDA to your installed `nvcc`:** `run_actionmeshv2.ps1` auto-selects `cu130` / `cu128` / `cu126` / `cu124` from your installed CUDA Toolkit (`CUDA_PATH`) to avoid `CUDA mismatch` build errors.
3. **VS 2022+ Build Tools (C++20) is required for `diso` & `gsplat.csrc`:** `torch 2.14` headers use C++20 (`std::strong_ordering`); VS 2019 (C++17) fails to compile. Install VS 2022 Build Tools via:
   ```powershell
   winget install Microsoft.VisualStudio.2022.BuildTools --exact --accept-source-agreements --accept-package-agreements --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```
4. **`gsplat 1.5.3` needs `-std=c++20`:** `run_actionmeshv2.ps1` automatically patches `c++17` → `c++20` in `gsplat/setup.py` before building `gsplat.csrc` (do not rely on the pure-Python `py3-none-any.whl` wheel, which lacks `gsplat.csrc`).
5. **Verified end-to-end RTX 4090 benchmarks (with TouchDesigner 2025.32460 live):**
   - `kangaroo_ref` (`{Video + 3D} → 4D` Mesh, 46 frames): **`24.3 s`** (`4,010` verts / `6,500` faces shaded mesh)
   - `custom_waving_robot` (opaque `.mp4` `Video → 4D` Mesh via RMBG-1.4 + TripoSG + `--low_vram`, 24 frames): **`41.1 s`** (`50,002` verts / `100,000` faces shaded mesh)
   - Photorealistic 3D PBR `Video → 4D` Mesh suite (4× SSAA Cook-Torrance GGX studio renders, 24 frames each via RMBG-1.4 + TripoSG + `diso` + `--low_vram`, rendered in TD POPs with **POPs Reconstruction v2**: sticky Frame-0 video projection + `Temposmooth` + 3-point studio lighting + `192×192` Teddy volumetric `deletePOP`): **`36–50 s`** each (`~50k` verts / `~100k` faces, `Strictfit` passed, `0` errors/warnings):
     - `pbr_jellyfish`: `49,922` verts / `99,840` faces (`50.5 s`, `p90=0.077`)
     - `pbr_titanium_mech`: `49,999` verts / `99,994` faces (`p90=0.054`)
     - `pbr_porcelain_creature`: `50,002` verts / `100,000` faces (`36.0 s`, `p90=0.050`)
   - `alien_ref` (`Video → 4D` Mesh via TripoSG + `diso`, 91 frames): **`~65 s`** (`50,002` verts / `100,000` faces shaded mesh)
   - `robot_dance_ref` (`Video → 4D` 3D Gaussians via TripoSplat + `gsplat.csrc` + `--low_vram`, 91 frames): **`147.0 s`** (`65,459` 3D Gaussians rendered with SH DC color)
   - `camel_ref` (`{Video + 3D} → 4D` 3D Gaussians, 90 frames): **`373.3 s`** (`65,488` 3D Gaussians + 90 `.ply` frames)

   <p align="center">
     <img src="docs/td_pbr_jellyfish_mesh.png" alt="PBR Jellyfish Video->4D Mesh with Sticky Frame-0 Projection in TD POPs" width="48%">
     <img src="docs/td_pbr_titanium_mech_mesh.png" alt="PBR Titanium Mech Video->4D Mesh with Sticky Frame-0 Projection in TD POPs" width="48%">
   </p>
   <p align="center">
     <img src="docs/td_pbr_porcelain_creature_mesh.png" alt="PBR Porcelain Creature Video->4D Mesh with Sticky Frame-0 Projection in TD POPs" width="48%">
     <img src="docs/td_pbr_volumetric_v2.png" alt="Live 192x192 Teddy EDT + deletePOP Volumetric Reconstruction v2 from Opaque PBR MP4" width="48%">
   </p>
6. **Geodesic vs Euclidean Skinning on Meshes:** Triangulated meshes (such as `kangaroo_ref`, `alien_ref`, and custom `.ply`/`.obj` assets) automatically use **UV-seam-welded Geodesic k-NN Skinning** (`pop_deformer/geodesic_skin_mod` → `sGeodesic`), matching Meta's `MeshDeformation` so close limbs in rest pose (e.g. kangaroo hind feet and tail) never glue or stretch across empty space, while reducing GPU skinning from `O(128)` to `O(6)` texture fetches per vertex.
   <p align="center">
     <img src="docs/td_kangaroo_geodesic_fix.png" alt="Kangaroo Mesh with UV-Seam-Welded Geodesic k-NN GPU Skinning in TD POPs" width="56%">
   </p>
7. **TouchDesigner parameter tips:** Keep `Sharpness` near **`3.0`** (`1.0` over-blends weights across opposite limbs). Inside sub-COMPs, always point `parameterexecuteDAT` `op` to `parent.Amv2` instead of `..`, and never reference `me.numImages` inside `moviefileinTOP.par.index` (use `textendright = 'cycle'` instead to avoid cook dependency loops).

---

## Overview

**ActionMeshV2** animates 3D assets, as meshes or 3D Gaussians, from videos of any length:

- **Video → 4D**: generate an animated 3D asset from a video
- **{Video + 3D} → 4D**: animate your own 3D asset to follow a video

## Installation

You need an NVIDIA GPU and [PyTorch](https://pytorch.org/get-started) >= 2.4 with
torchvision, for your CUDA version.

```bash
git clone https://github.com/facebookresearch/ActionMeshV2.git
cd ActionMeshV2
git submodule update --init --recursive
pip install -r requirements.txt
pip install -e .
pip install diso --no-build-isolation
pip install gsplat --no-binary gsplat --no-build-isolation
```

The weights are downloaded from Hugging Face on first use (into its cache, or `--local_dir <folder>`):

| Model | Source |
|-------|--------|
| ActionMeshV2 (motion diffusion model; decoupler and coupler of the chosen representation) | [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) |
| DINOv2 (video encoder) | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) |
| TripoSG (meshes: VAE, image-to-3D) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) |
| TripoSplat (3D Gaussians only: VAE, image-to-3D, DINOv3, FLUX.2 VAE encoder) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) |
| RMBG-1.4 (the mask of frames without alpha) | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) |

## Quick start

### Video → 4D

```bash
# Mesh
python inference/video_to_4d.py --input assets/alien --output output/alien
# 3D Gaussians
python inference/video_to_4d.py --input assets/robot_dance --representation gaussians --output output/robot_dance
```

### {Video + 3D} → 4D

The asset should be posed as the first frame of the video (see [Input](#input)).

```bash
# Mesh
python inference/video_to_4d.py --input assets/kangaroo --asset assets/kangaroo.glb --output output/kangaroo
# 3D Gaussians
python inference/video_to_4d.py --input assets/camel --asset assets/camel.ply --representation gaussians --output output/camel
```

> **Tip:** on a GPU with less memory, add `--low_vram` (`low_vram=True` in Python): same
> results, slower.

### Python

```python
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.video import BackgroundRemover, load_frames, preprocess_frames, video_fps

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians
frames = preprocess_frames(load_frames("video.mp4"), BackgroundRemover("cuda"))
animation = amv2.animate(frames, asset="mesh.glb")  # or "gaussians.ply" for 3D Gaussians; asset=None: Video → 4D
animation.save("output/", fps=video_fps("video.mp4"))  # 3D Gaussians: animation.save("output/")
```

### Decouple / couple

The factorization on its own: decouple an asset (mesh or 3D Gaussians) into its pose and its
identity, animate the pose in any way, then couple the identity with the new poses to decode
the asset in them:

```python
from actionmeshv2.pipeline import ActionMeshV2

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians

# asset -> pose (its 128 reference nodes) + identity
factorization = amv2.decouple("mesh.glb")  # or "gaussians.ply"
pose, identity = factorization.node_positions, factorization.identity  # (128, 3), (L, 64)

# Animate the pose: node positions (T, 128, 3) and rotations from the reference pose
# (T, 128, 3, 3), in the frame of the asset
new_positions, new_rotations = ...

# new poses + identity -> the asset in each new pose
assets = amv2.couple(factorization, new_positions, new_rotations)  # T meshes or Gaussians
```

## Examples

We provide example inputs in `assets/`, with the output you should get, to test
your installation (commands in [Quick start](#quick-start)):

| Example | Type | Expected output |
|---------|------|-----------------|
| `alien/` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="https://github.com/user-attachments/assets/733fa480-1117-42b4-8359-5baa94d29e82" width="120"><br><sub>`render_mesh_blender.py --azimuth -90 --fps 12`</sub> |
| `kangaroo/` + `kangaroo.glb` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![46 frames](https://img.shields.io/badge/46_frames-6b7280) | <img src="https://github.com/user-attachments/assets/74d53073-c47c-415c-9f40-4aa288344795" width="120"><br><sub>`render_mesh_blender.py --azimuth 90`</sub> |
| `robot_dance/` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="https://github.com/user-attachments/assets/b3abc763-fdd3-40da-8ab1-c5e424af5488" width="120"><br><sub>`render_gaussians.py --fps 12`</sub> |
| `camel/` + `camel.ply` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![90 frames](https://img.shields.io/badge/90_frames-6b7280) | <img src="https://github.com/user-attachments/assets/f6b6d1a3-c314-4822-ab1a-47e1bebed1c6" width="120"><br><sub>`render_gaussians.py --azimuth -90`</sub> |

## Input

- `--input`: a video file, or a folder of frames (sorted by file name), of at least 16 frames.
- `--asset` ({Video + 3D} → 4D): a mesh (GLB or OBJ) or 3D Gaussians (PLY), posed as the first
  frame of the video (pick it with `--start_frame`), with Y as up axis (the glTF convention).
  A mesh keeps its topology, UVs and textures.

> **Note:** the subject is cropped by its mask: the frames' own alpha, or else one from
> RMBG-1.4, which only handles simple, flat backgrounds (e.g. white). For real videos,
> extract the subject first, e.g. with the [SAM 2 demo](https://sam2.metademolab.com/demo).

## Output

| | Mesh | 3D Gaussians |
|---|---|---|
| Animated asset | `animated.glb` (Blender, any glTF viewer): a glTF skin with up to 4 joints per vertex, or one morph target per frame with `--glb_format morph` (exact but larger)<br>`frames/mesh_###.glb`: one mesh per frame, with `--save_frames` | `gaussians/frame_###.ply`: the 3D Gaussians of every frame |
| Deformation nodes | `nodes.npz` | `nodes.npz` |

`nodes.npz` holds the deformation node positions `(T, K, 3)` and rotations `(T, K, 3, 3)` relative to the
reference pose, and the deformation node indices `(K,)` among the vertices or Gaussians of the reference asset.

## Rendering

The scripts in `rendering/` turn the outputs into videos, from a camera that frames the
whole animation. They are optional.

| | `render_mesh_blender.py` | `render_gaussians.py` | `render_mesh_pytorch3d.py` |
|---|---|---|---|
| Input | `animated.glb` | `gaussians/` | `animated.glb` |
| Result | The mesh with its textures (mint clay if it has none) | The 3D Gaussians, on white | A quick clay preview of the mesh |
| Needs | [Blender](https://www.blender.org/download/) >= 3.5 (nothing to install in Python) | gsplat (see [Installation](#installation)) | [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) |
| Command | `blender -b -P rendering/render_mesh_blender.py -- --input output/kangaroo/animated.glb` | `python rendering/render_gaussians.py --input output/camel/gaussians` | `python rendering/render_mesh_pytorch3d.py --input output/kangaroo/animated.glb` |

All three take `--azimuth`, `--elevation` and `--size`. Blender renders with Cycles, on
the GPU when there is one (the first GPU render compiles its kernels, for a few minutes).

## License

See [LICENSE](LICENSE.txt).

## Acknowledgements

ActionMeshV2 builds upon the following open-source projects. We thank the authors for making
their work available:

| Project | Description |
|---------|-------------|
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Image-to-3D mesh generation and mesh VAE |
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | Image-to-3D Gaussian generation and 3D Gaussian VAE ([TripoSplat-Training](https://github.com/runjie-yan/TripoSplat-Training) for its encoder) |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Self-supervised vision features |
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion model framework |
| [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | Background removal model |

## Citation

```bibtex
@article{ActionMeshV2,
  author = {Remy Sabathier and David Novotny and Niloy J. Mitra and Tom Monnier},
  title = {ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation},
  year = {2026},
}
```
