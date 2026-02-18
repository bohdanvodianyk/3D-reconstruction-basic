import numpy as np
import open3d as o3d
from pathlib import Path

def qvec2rotmat(q):
    # COLMAP q = [qw, qx, qy, qz]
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
        i += 2  # skip 2D points line
    return images

def build_camera_vector_lines(images, pc_extent, n_show=50):
    # Forward axis in COLMAP camera coords: +Z (x right, y down, z forward)
    axis_cam = np.array([0, 0, 1.0], dtype=np.float64)

    # vector length relative to scene size
    vlen = 0.10 * pc_extent

    pts = []
    lines = []
    colors = []
    spheres = []

    show = images[:min(n_show, len(images))]
    for k, im in enumerate(show):
        R = qvec2rotmat(im["q"])       # world to cam
        t = im["t"]
        C = -R.T @ t                   # camera center in world
        v = R.T @ axis_cam             # forward direction in world
        v = v / (np.linalg.norm(v) + 1e-12)

        p0 = C
        p1 = C + vlen * v

        base = len(pts)
        pts.extend([p0, p1])
        lines.append([base, base+1])
        colors.append([1.0, 0.2, 0.2])

        sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.01 * pc_extent)
        sph.translate(C)
        sph.paint_uniform_color([0.2, 0.2, 1.0])
        spheres.append(sph)

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.array(pts)),
        lines=o3d.utility.Vector2iVector(np.array(lines))
    )
    ls.colors = o3d.utility.Vector3dVector(np.array(colors))
    return [ls] + spheres

if __name__ == "__main__":
    model_dir = Path("outputs/colmap/model_txt")
    pts, cols = load_points3D_txt(model_dir / "points3D.txt")
    images = load_images_txt(model_dir / "images.txt")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)

    bbox = pcd.get_axis_aligned_bounding_box()
    extent = np.linalg.norm(bbox.get_extent())

    cam_geoms = build_camera_vector_lines(images, pc_extent=extent, n_show=100)

    o3d.visualization.draw_geometries([pcd, *cam_geoms], window_name="Point cloud + cameras + vectors")
