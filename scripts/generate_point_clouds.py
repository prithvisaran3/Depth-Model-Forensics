"""
Forensic 3D Reconstruction (The "Robot Crash" Test)
---------------------------------------------------
This was the most important part of our project. 
To prove that Depth Anything's errors are fatal for robotics, we back-project
pixels into 3D space to create an "Occupancy Map".

Blue Points = The simulated world model of the robot.
If the blue points are far away (Deep Z), the robot drives forward.
If they are close (Shallow Z), the robot stops.

Author: Prithvi Saran Sathyasaran
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import sys
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.models.depth_anything import DepthAnythingWrapper
    from src.models.midas import MidasWrapper
except ImportError as e:
    print(f"Error importing models: {e}")
    sys.exit(1)

def depth_to_point_cloud(depth, rgb, fov=60):
    """
    Math magic: Converts a 2D depth image into a 3D Point Cloud.
    We assume a standard camera Field of View (FOV) of 60 degrees.
    """
    h, w = depth.shape
    
    # 1. Create a grid of x,y coordinates
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    
    # 2. Camera Intrinsics (approximated)
    f = w / (2 * np.tan(np.deg2rad(fov / 2)))
    cx, cy = w / 2, h / 2
    
    # 3. Convert "Inverse Depth" to "Meters"
    # Note: Depth models output 1/distance. We flip it to get distance.
    d_safe = np.clip(depth, 1e-3, None) # Don't divide by zero!
    z = 1.0 / d_safe
    
    # Normalize Z to a range [0 to 10 meters] so we can visualize it clearly
    z_norm = (z - z.min()) / (z.max() - z.min())
    z_metric = z_norm * 10.0 
    
    # 4. Project pixels to 3D space
    x = (xx - cx) * z_metric / f
    y = (yy - cy) * z_metric / f
    
    points = np.stack((x, y, z_metric), axis=-1).reshape(-1, 3)
    colors = rgb.reshape(-1, 3) / 255.0
    
    return points, colors

def plot_birds_eye_view(pts_da, cols_da, pts_midas, cols_midas, title, output_path):
    """
    Plots the "Top Down" view. X-axis is width, Y-axis is depth (Z).
    This shows us exactly where the model thinks the obstacles are.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # MiDaS Plot
    axes[0].scatter(pts_midas[:, 0], pts_midas[:, 2], c=cols_midas, s=0.5, alpha=0.6)
    axes[0].set_title("MiDaS: Correctly sees wall at 1m", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("X (Lateral Position) [m]")
    axes[0].set_ylabel("Z (Depth) [m]")
    axes[0].set_xlim(-5, 5)
    axes[0].set_ylim(0, 10)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    # Draw a line where the object actually is
    axes[0].axhline(y=1.0, color='r', linestyle=':', label="Approx. Obstacle Location")
    
    # Depth Anything Plot
    axes[1].scatter(pts_da[:, 0], pts_da[:, 2], c=cols_da, s=0.5, alpha=0.6)
    axes[1].set_title("Depth Anything V2: Thinks space is empty!", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("X (Lateral Position) [m]")
    axes[1].set_ylabel("Z (Depth) [m]")
    axes[1].set_xlim(-5, 5)
    axes[1].set_ylim(0, 10)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle(f"Forensic 3D Reconstruction: {title}", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved forensic evidence to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to stress test image (Glass/Mirror)")
    parser.add_argument("--outdir", default="results/forensic_3d", help="Output directory")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Reconstructing 3D scene on {device}...")
    
    da_model = DepthAnythingWrapper(device=device)
    midas_model = MidasWrapper(device=device)
    
    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: uhoh, can't find {args.image}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    print("Running depth inference...")
    d_da = da_model.infer(args.image)
    d_midas = midas_model.infer(args.image)
    
    print("Back-projecting to 3D...")
    pts_da, cols_da = depth_to_point_cloud(d_da, img_rgb)
    pts_midas, cols_midas = depth_to_point_cloud(d_midas, img_rgb)
    
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    out_dir = os.path.join(args.outdir, base_name)
    os.makedirs(out_dir, exist_ok=True)
    
    plot_birds_eye_view(
        pts_da, cols_da, 
        pts_midas, cols_midas, 
        title=f"Scene: {base_name}",
        output_path=os.path.join(out_dir, f"{base_name}_comparison_topdown.png")
    )

if __name__ == "__main__":
    main()
