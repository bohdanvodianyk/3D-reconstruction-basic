# 3D Reconstruction Test (COLMAP + Python)

This repo is a minimal, practical pipeline to go from a short video → a sparse 3D point cloud + camera poses (SfM), then visualize and apply a simple transform + metric scaling.

It was built to be **easy to reproduce on Windows** using **COLMAP CLI** (no GUI required).

---

## Requirements

- Windows + PowerShell
- **COLMAP** available in terminal:
  ```powershell
  colmap -h
  ```
- Python 3.10+ (venv recommended)

Install Python deps:
```powershell
pip install numpy opencv-python open3d tqdm
```

---

## Project layout

```
data/
  IMG_7483.mp4                  # input video
outputs/
  images/                       # extracted frames
  colmap/                       # database + sparse model + TXT export
  pointcloud_transformed_meters.ply
scripts/
  0_extract_frames.py
  2_visualize_scene.py
  3_transform_object.py
  4_validate_scale.py
1_run_colmap.py                 # COLMAP SfM pipeline (CLI)
```

---

## Step 1 — Extract up to 100 frames from the video

**Goal:** convert the input video into a small set of RGB images for SfM.

Run:
```powershell
python scripts/0_extract_frames.py
```

Actual code used (core call):
```python
extract_uniform_frames(
    video_path="data/IMG_7483.mp4",
    out_dir="outputs/images",
    max_frames=100
)
```

Output:
- `outputs/images/frame_0000.png` … `frame_0099.png`

---

## Step 2 — Reconstruct with COLMAP (SfM)

**Goal:** estimate camera poses + build a sparse colored point cloud.

Run from project root:
```powershell
python 1_run_colmap.py
```

Actual COLMAP commands executed inside `1_run_colmap.py`:
```text
colmap feature_extractor --database_path outputs/colmap/database.db --image_path outputs/images ...
colmap sequential_matcher --database_path outputs/colmap/database.db ...
colmap mapper --database_path outputs/colmap/database.db --image_path outputs/images --output_path outputs/colmap/sparse
colmap model_converter --input_path outputs/colmap/sparse/0 --output_path outputs/colmap/model_txt --output_type TXT
```

Output:
- `outputs/colmap/sparse/<model_id>/` (binary SfM model)
- `outputs/colmap/model_txt/` with:
  - `cameras.txt`
  - `images.txt`
  - `points3D.txt`

---

## Step 3 — Visualize point cloud + camera centers + camera vectors

**Goal:** check the reconstruction quality and show camera poses.

Run:
```powershell
python scripts/2_visualize_scene.py
```

What the script does (logic):
- reads `points3D.txt` → Open3D colored point cloud
- reads `images.txt` → camera centers in world coordinates
- draws a forward camera vector (optical axis) as a line for each camera

---

## Step 4 — Transform the point cloud using a camera vector

**Goal:** apply the assignment transform:
- translate the object **5 units** along a selected camera vector
- rotate **60° clockwise** around the same vector

Run:
```powershell
python scripts/3_transform_object.py
```

Notes about definitions:
- “camera vector” = camera **forward direction** (optical axis) expressed in world coordinates
- “clockwise” is implemented as a **negative rotation angle** around the axis (right-hand rule)

Output:
- `outputs/pointcloud_transformed_meters.ply`

---

## Step 5 — Scale to metric units and validate by measuring distances

**Goal:** convert COLMAP units to meters and validate with point picking.

Scaling used:
- **1 unit = 20 cm = 0.2 m**
- multiply all 3D coordinates by **0.2**

Validation:
```powershell
python scripts/4_validate_scale.py
```

How to pick points in the Open3D window:
- **Shift + Left click** to pick points
- press **Q** (or Esc) to finish  
The script prints distances between picked points (in meters).

---

## Troubleshooting (quick)

- **OpenCV cannot open MP4:** your video codec may be HEVC/H.265. Convert to H.264 (ffmpeg) and retry frame extraction.
- **COLMAP GUI fails on Windows:** ignore it; this repo uses **CLI only**.
- **No `outputs/colmap/sparse/0`:** re-record the video with more texture and parallax (slow orbit around object, good lighting).
- **GPU issues:** set `use_gpu=False` inside `1_run_colmap.py` (or remove GPU flags).
