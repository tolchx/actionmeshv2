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
  <img src="docs/preview.png" alt="ActionMeshV2 native TouchDesigner POPs integration" width="640">
</p>

This fork adds a **100% GPU-native TouchDesigner 2025+ POP (Point Operator)** integration inside [`TD/v1.toe`](TD/v1.toe) (`/project1/ActionMeshV2`) that runs ActionMeshV2's 128-node deformation model in real time on both **3D Gaussians (`.ply`)** and **meshes**.

### Architecture (`/project1/ActionMeshV2`)

| Sub-COMP | Core Operators | Role |
|---|---|---|
| `nodes_rig/` | `scriptTOP` (`128×5` `rgba32float`) → `toptoPOP` → `proximityPOP` | Loads `nodes.npz` (`positions`, `rotations`) or runs demo motion (`walk_wave`, `twist_dance`, `jump_squash`, `noise_flow`) sampled onto the active asset via Farthest Point Sampling (FPS). Builds a live 128-point POP rig and ARAP-style tether graph. |
| `pop_deformer/` | `pointfileinPOP` → `switchPOP` → `glslPOP` | Loads Meta's `assets/camel.ply` (65,488 3D Gaussians with `thinstep=4`, SH DC color & sigmoid opacity), procedural mesh, or custom `.ply`/`.obj`. Computes exact ActionMeshV2 Gaussian-weighted Linear Blend Skinning (LBS) across the `k_nn` nearest deformation nodes in a single GPU compute shader. |
| `visualizer/` | `geometryCOMP` (`pointspriteMAT`, instanced spheres, tethers, `gridPOP`) → `renderTOP` | Real-time `1280×720` `rgba16float` preview with orbiting `cameraCOMP`, `lightCOMP`, and `4x` AA output to `/project1/ActionMeshV2_Preview`. |

### Exact GPU Deformation Formula (`glslPOP`)

Matching `actionmeshv2/representations/mesh/deformation.py`:

```glsl
// Gaussian weights over the uKnn nearest deformation nodes
bw = max(maxSq / (uSharpness * uSharpness), 1e-8);
w_j = exp(-(d_j^2 - minSq) / (2.0 * bw));
posed = sum_j (w_j / sum_w) * (R_j * (x - g_j) + p_j);
```

### Custom Parameters (`/project1/ActionMeshV2`)

- **ActionMesh**: `Assetmode` (`camel_ply` / `mesh_proc` / `custom_file`), `Assetfile`, `Nodesfile` (`nodes.npz`), `Motionmode` (`walk_wave`, `twist_dance`, `jump_squash`, `noise_flow`, `npz_file`), `Reload`
- **Motion**: `Play`, `Speed`, `Frame`, `Knn` (default `6`), `Sharpness` (default `3.0`), `Deformstrength`
- **Procedural**: `Noiseamp`, `Noisefreq`, `Twistamp` (live procedural offsets injected directly onto the 128 nodes)
- **Display**: `Shownodes`, `Showtethers`, `Pointsize`, `Camdist`, `Camorbit`
- **Video**:
  - `Videosource`: official reference sequences (`assets/camel`, `assets/alien`, `assets/kangaroo`, `assets/robot_dance`) or `custom_video`
  - `Videomode`: `ref_overlay` (3D asset + 128 nodes + synced PiP video), `live_drive`, or `video_reconstruct` (live GPU Video → 3D POP volumetric reconstruction)
  - `Videopip`, `Reconstructdepth`, `Maskthreshold`
  - **`Install CUDA Environment` (`Setupcuda`)**: checks `.venv-cuda` or launches `run_actionmeshv2.ps1 -Mode setup` in a PowerShell window directly from TouchDesigner
  - **`Run ActionMeshV2 AI (CUDA)` (`Reconstructai`)**: runs `inference/video_to_4d.py` asynchronously and auto-loads the resulting `nodes.npz` into TouchDesigner (falls back to live POP 3D reconstruction if `.venv-cuda` is not installed yet)

### Installing the CUDA Environment & Generating Real `nodes.npz` (Windows)

You can install `.venv-cuda` **directly inside TouchDesigner** using the **`Install CUDA Environment`** button on the `Video` tab of `/project1/ActionMeshV2`, or from PowerShell via [`run_actionmeshv2.ps1`](run_actionmeshv2.ps1):

```powershell
# 1. Install PyTorch CUDA (cu130) + ActionMeshV2 dependencies in an isolated .venv-cuda
#    (automatically builds gsplat CUDA with VS 2022 + C++20 patch when VS 2022 Build Tools is present)
.\run_actionmeshv2.ps1 -Mode setup

# 2. Run real Meta inference on the sample kangaroo mesh (~24s on RTX 4090)
.\run_actionmeshv2.ps1 -Mode kangaroo

# 3. Run real Meta inference on the sample camel (3D Gaussians; ~6m on RTX 4090, requires compiled gsplat)
.\run_actionmeshv2.ps1 -Mode camel

# 4. Run on a custom video / asset
.\run_actionmeshv2.ps1 -Mode custom -InputPath video.mp4 -AssetPath asset.glb -Representation mesh -OutputPath output\my_scene
```

Then set `Nodesfile` to the generated `nodes.npz`, switch `Motionmode` to **Loaded nodes.npz**, and press `Reload` (or just click **`Run ActionMeshV2 AI (CUDA)`** in TD to do it automatically).

### Verified Windows Troubleshooting Notes (RTX 4090 / CUDA 13.0)

If you are setting up **3D Gaussians (`gaussians` mode: `camel_ref`, `robot_dance_ref`)** on Windows, keep these verified fixes in mind (all handled automatically by [`run_actionmeshv2.ps1`](run_actionmeshv2.ps1)):

1. **Match PyTorch CUDA to your installed `nvcc`:** CUDA 13.0 requires `torch+cu130` (`cu126` triggers a `CUDA mismatch` error when compiling extensions).
2. **VS 2022 Build Tools (C++20) is required for `gsplat.csrc`:** `torch 2.14` headers use C++20 (`std::strong_ordering`). VS 2019 (C++17) fails to compile. Install VS 2022 Build Tools via:
   ```powershell
   winget install Microsoft.VisualStudio.2022.BuildTools --exact --accept-source-agreements --accept-package-agreements --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```
3. **`gsplat 1.5.3` needs `-std=c++20` instead of `-std=c++17`:** Patch `c++17` → `c++20` in `gsplat/setup.py` before compiling with `vcvars64.bat` (otherwise `nvcc` fails on `torch/include/c10/util/intrusive_ptr.h`).
4. **Do not rely on the pure-Python `gsplat` wheel:** `py3-none-any.whl` allows `import gsplat` to succeed, but lacks `gsplat.csrc` CUDA kernels and fails at runtime inside `rasterization()`.
5. **Mesh mode (`{Video + 3D} → 4D`) works without `gsplat` or `diso`:** `kangaroo_ref` and custom `.glb`/`.obj` animations run out of the box with just `torch` + `requirements.txt`. Generating a new mesh from video (`alien_ref`, *Video → 4D*) requires `diso` (compiled automatically by `run_actionmeshv2.ps1 -Mode setup` when VS 2022 Build Tools is installed).
6. **Verified RTX 4090 benchmarks:**
   - `kangaroo_ref` (`mesh`, 46 frames): **`24.3 s`** (`nodes.npz` + `animated.glb`)
   - `camel_ref` (`gaussians`, 90 frames): **`373.3 s`** (`nodes.npz` + 90 `.ply` frames)
7. **TouchDesigner parameter tips:** Keep `Sharpness` near **`3.0`** (`1.0` over-blends weights across opposite limbs). Inside sub-COMPs, always point `parameterexecuteDAT` `op` to `parent.Amv2` instead of `..`.

> **Note:** `TD/v1.toe` defaults `Assetfile` to `C:/Users/Tolch/Documents/AI_Code/ActionMeshV2/repo/assets/camel.ply` — update it to your local `assets/camel.ply` path if opening from another folder.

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
