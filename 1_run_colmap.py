import shutil
import subprocess
from pathlib import Path


def run(cmd):
    print("\n>>", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def colmap_help(command: str) -> str:
    p = subprocess.run(["colmap", command, "-h"], capture_output=True, text=True, check=False)
    return (p.stdout or "") + "\n" + (p.stderr or "")


def has_option(command: str, opt_name: str) -> bool:
    return opt_name in colmap_help(command)


def gpu_opts_feature_extractor(use_gpu: bool = True, gpu_index: int = 0):
    if not use_gpu:
        if has_option("feature_extractor", "FeatureExtraction.use_gpu"):
            return ["--FeatureExtraction.use_gpu", "0"]
        if has_option("feature_extractor", "SiftExtraction.use_gpu"):
            return ["--SiftExtraction.use_gpu", "0"]
        return []

    if has_option("feature_extractor", "FeatureExtraction.use_gpu"):
        return ["--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.gpu_index", str(gpu_index)]
    if has_option("feature_extractor", "SiftExtraction.use_gpu"):
        return ["--SiftExtraction.use_gpu", "1", "--SiftExtraction.gpu_index", str(gpu_index)]
    return []


def gpu_opts_matcher(matcher_cmd: str, use_gpu: bool = True, gpu_index: int = 0):
    if not use_gpu:
        if has_option(matcher_cmd, "FeatureMatching.use_gpu"):
            return ["--FeatureMatching.use_gpu", "0"]
        if has_option(matcher_cmd, "SiftMatching.use_gpu"):
            return ["--SiftMatching.use_gpu", "0"]
        return []

    if has_option(matcher_cmd, "FeatureMatching.use_gpu"):
        return ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.gpu_index", str(gpu_index)]
    if has_option(matcher_cmd, "SiftMatching.use_gpu"):
        return ["--SiftMatching.use_gpu", "1", "--SiftMatching.gpu_index", str(gpu_index)]
    return []


def pick_best_sparse_model(sparse_dir: Path) -> Path:
    candidates = []
    for d in sparse_dir.iterdir():
        if d.is_dir() and d.name.isdigit():
            pts_bin = d / "points3D.bin"
            size = pts_bin.stat().st_size if pts_bin.exists() else 0
            candidates.append((size, d))
    if not candidates:
        raise RuntimeError(f"No sparse models found inside: {sparse_dir}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def run_colmap(
    images_dir: str = "outputs/images",
    out_dir: str = "outputs/colmap",
    single_camera: bool = True,
    camera_model: str = "SIMPLE_RADIAL",
    use_gpu: bool = True,
    gpu_index: int = 0,
    use_sequential_matcher: bool = True,
    sequential_overlap: int = 10,
):
    # Resolve relative paths from *current working directory*
    cwd = Path.cwd()
    images_dir = (cwd / images_dir).resolve() if not Path(images_dir).is_absolute() else Path(images_dir)
    out_dir = (cwd / out_dir).resolve() if not Path(out_dir).is_absolute() else Path(out_dir)

    print("CWD:", cwd)
    print("Images dir:", images_dir)
    print("Output dir:", out_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    db_path = out_dir / "database.db"
    sparse_dir = out_dir / "sparse"
    txt_dir = out_dir / "model_txt"

    # Clean previous outputs
    if db_path.exists():
        db_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    if txt_dir.exists():
        shutil.rmtree(txt_dir)

    sparse_dir.mkdir(parents=True, exist_ok=True)

    # 1) Feature extraction
    fe_cmd = [
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.camera_model", camera_model,
    ]
    if single_camera:
        fe_cmd += ["--ImageReader.single_camera", "1"]
    fe_cmd += gpu_opts_feature_extractor(use_gpu=use_gpu, gpu_index=gpu_index)
    run(fe_cmd)

    # 2) Matching
    if use_sequential_matcher:
        matcher = "sequential_matcher"
        m_cmd = [
            "colmap", matcher,
            "--database_path", str(db_path),
            "--SequentialMatching.overlap", str(sequential_overlap),
            "--SequentialMatching.loop_detection", "1",
        ]
    else:
        matcher = "exhaustive_matcher"
        m_cmd = ["colmap", matcher, "--database_path", str(db_path)]

    m_cmd += gpu_opts_matcher(matcher, use_gpu=use_gpu, gpu_index=gpu_index)
    run(m_cmd)

    # 3) Mapping
    run([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--output_path", str(sparse_dir),
        "--Mapper.ba_refine_principal_point", "0",
    ])

    best_model = pick_best_sparse_model(sparse_dir)
    print("Picked sparse model:", best_model)

    # 4) Convert to TXT
    txt_dir.mkdir(parents=True, exist_ok=True)
    run([
        "colmap", "model_converter",
        "--input_path", str(best_model),
        "--output_path", str(txt_dir),
        "--output_type", "TXT"
    ])

    print("\n✅ Done. TXT model:", txt_dir)


if __name__ == "__main__":
    run_colmap(
        images_dir="outputs/images",
        out_dir="outputs/colmap",
        use_gpu=True,
        gpu_index=0,
        use_sequential_matcher=True,
        sequential_overlap=10
    )
