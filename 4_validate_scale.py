import numpy as np
import open3d as o3d

def pick_points(pcd):
    print("\nInstructions:")
    print(" - Shift + Left click to pick points")
    print(" - Press 'Q' or 'Esc' to close the window")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="Pick points (Shift+Click), then Q")
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    return vis.get_picked_points()

if __name__ == "__main__":
    pcd = o3d.io.read_point_cloud("outputs/pointcloud_transformed_meters.ply")
    pts = np.asarray(pcd.points)

    idxs = pick_points(pcd)
    if len(idxs) < 2:
        raise RuntimeError("Pick at least 2 points to measure a distance.")

    # Example: compute pairwise distances for the selected points
    picked = pts[idxs]
    print("\nPicked indices:", idxs)
    for i in range(len(picked)):
        for j in range(i+1, len(picked)):
            d = np.linalg.norm(picked[i] - picked[j])
            print(f"Distance P{i}-P{j}: {d:.4f} m")
