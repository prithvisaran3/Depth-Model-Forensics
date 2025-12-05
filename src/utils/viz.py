import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

def normalize_depth(depth):
    """Normalize depth to 0-1 range for visualization."""
    d_min = depth.min()
    d_max = depth.max()
    if d_max - d_min > 0:
        return (depth - d_min) / (d_max - d_min)
    return depth

def save_comparison(image_path, depth_midas, depth_da, output_path):
    """Saves a side-by-side comparison: Original | MiDaS | Depth Anything."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    norm_midas = normalize_depth(depth_midas)
    norm_da = normalize_depth(depth_da)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Original
    axes[0].imshow(img)
    axes[0].set_title("Original Image", fontsize=16)
    axes[0].axis("off")
    
    # MiDaS
    axes[1].imshow(norm_midas, cmap="inferno")
    axes[1].set_title("Baseline: MiDaS v3.1", fontsize=16)
    axes[1].axis("off")
    
    # Depth Anything
    axes[2].imshow(norm_da, cmap="inferno")
    axes[2].set_title("Depth Anything V2", fontsize=16)
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved comparison to {output_path}")
