import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def run_ablation():
    # Load synthetic depth
    depth_path = "results/synthetic_depth.npy"
    if not os.path.exists(depth_path):
        print("Synthetic depth not found.")
        return

    depth_map = np.load(depth_path)
    norm_depth = normalize_depth(depth_map)
    
    gen = StereogramGenerator()
    
    # Ablation 1: Tile Width
    tile_widths = [50, 100, 150]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, tw in zip(axes, tile_widths):
        disp = depth_to_disparity(norm_depth, max_disp=40)
        sg = gen.generate_stereogram(disp, tile_width=tw)
        ax.imshow(sg)
        ax.set_title(f"Tile Width: {tw}")
        ax.axis('off')
    plt.tight_layout()
    plt.savefig("results/ablation_tile_width.png")
    print("Saved results/ablation_tile_width.png")
    
    # Ablation 2: Max Disparity
    max_disps = [20, 40, 60]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, md in zip(axes, max_disps):
        disp = depth_to_disparity(norm_depth, max_disp=md)
        sg = gen.generate_stereogram(disp, tile_width=100)
        ax.imshow(sg)
        ax.set_title(f"Max Disp: {md}")
        ax.axis('off')
    plt.tight_layout()
    plt.savefig("results/ablation_max_disp.png")
    print("Saved results/ablation_max_disp.png")

if __name__ == "__main__":
    run_ablation()
