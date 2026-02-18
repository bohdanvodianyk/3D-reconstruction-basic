import numpy as np
import open3d as o3d
from pathlib import Path

def qvec2rotmat(q):
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2*qy*qy - 2*qz*qz,     2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,         1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,         2*qy*qz + 2*qx*qw,     1 - 2*qx*qx - 2*qy*qy]
    ], dtype=np.float64)

def load_points3D_txt(path):
    pts, cols = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or len(line.strip()) == 0:
                continue
            parts = line.split()
            x, y, z = map(float, parts[1:4])
            r, g, b = map(int, parts[4:7])
            pts.append([x, y, z])
            cols.append([r/255.0, g/255.0, b/255.0])
    return np.array(pts), np.array(cols)

def load_images_txt(path):
    images = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#") or len(line) == 0:
            i += 1
            continue
        parts = line.split()
        image_id = int(parts[0])
        q = np.array(list(map(float, parts[1:5])))
        t = np.array(list(map(float, parts[5:8])))
        cam_id = int(parts[8])
        name = parts[9]
        images.append({"id": image_id, "q": q, "t": t, "cam_id": cam_id, "name": name})
        i += 2
    return images

def rodrigues(axis, angle_rad):
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ], dtype=np.float64)
    I = np.eye(3)
    R = I + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)
    return R

def transform_object(points, cam_center, cam_vec, translate_units=5.0, rotate_deg=60.0):
    """
    Rotate around axis line passing through cam_center with direction cam_vec,
    then translate along that axis.
    Clockwise (as seen looking along cam_vec) => negative angle (RH rule).
    """
    v = cam_vec / (np.linalg.norm(cam_vec) + 1e-12)

    angle = -np.deg2rad(rotate_deg)  # clockwise
    R = rodrigues(v, angle)

    # rotate around axis through cam_center
    p = points - cam_center[None, :]
    p_rot = (R @ p.T).T
    points_rot = p_rot + cam_center[None, :]

    # translate along vector
    points_tr = points_rot + translate_units * v[None, :]
    return points_tr

if __name__ == "__main__":
    model_dir = Path("outputs/colmap/model_txt")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    pts, cols = load_points3D_txt(model_dir / "points3D.txt")
    images = load_images_txt(model_dir / "images.txt")

    # Pick one arbitrary camera (here: first)
    chosen = images[0]
    R_wc = qvec2rotmat(chosen["q"])   # world -> cam
    t = chosen["t"]
    C = -R_wc.T @ t                  # camera center in world
    v = R_wc.T @ np.array([0, 0, 1.0])  # camera forward in world
    v = v / (np.linalg.norm(v) + 1e-12)

    # 1) Translate 5 units along camera vector + 2) rotate 60° clockwise around it
    pts_tf = transform_object(pts, cam_center=C, cam_vec=v, translate_units=5.0, rotate_deg=60.0)

    # 3) Scale to metric: 1 unit = 0.2 m
    scale_to_meters = 0.2
    pts_tf_m = pts_tf * scale_to_meters
    C_m = C * scale_to_meters  # keep if you want to visualize together in meters

    # Save transformed point cloud (meters)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_tf_m)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    out_path = out_dir / "pointcloud_transformed_meters.ply"
    o3d.io.write_point_cloud(str(out_path), pcd)
    print("Saved:", out_path)

    # Quick visualize result alone
    o3d.visualization.draw_geometries([pcd], window_name="Transformed point cloud (meters)")
