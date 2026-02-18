import cv2
import os
from tqdm import tqdm

def extract_uniform_frames(video_path: str, out_dir: str, max_frames: int = 100):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError("Video has 0 frames.")

    step = max(1, total // max_frames)
    kept = 0
    idx = 0

    pbar = tqdm(total=min(max_frames, total), desc="Extracting frames")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if idx % step == 0:
            fname = os.path.join(out_dir, f"frame_{kept:04d}.png")
            cv2.imwrite(fname, frame)
            kept += 1
            pbar.update(1)
            if kept >= max_frames:
                break

        idx += 1

    cap.release()
    pbar.close()
    print(f"Saved {kept} frames to: {out_dir}")

if __name__ == "__main__":
    extract_uniform_frames(
        video_path="data/IMG_7483.mp4",
        out_dir="outputs/images",
        max_frames=100
    )
