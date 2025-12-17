"""
Systematic Analysis Pipeline
----------------------------
This script runs our two contenders (Depth Anything V2 vs MiDaS) on the stress test dataset.
Crucially, it computes the "Stability Variance Map" - a pixel-wise measure of how much
the model's prediction jitters when the input image has noise.

High Variance (Red) = Unstable (Model is guessing)
Low Variance (Blue) = Stable (Model is confident... or confidently wrong)

Author: Prithvi Saran Sathyasaran
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import sys
from tqdm import tqdm
import torch

# Add src to path to import model wrappers
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.models.depth_anything import DepthAnythingWrapper
    from src.models.midas import MidasWrapper
except ImportError as e:
    print(f"Error importing model wrappers: {e}")
    sys.exit(1)

def normalize_depth(depth):
    """Normalize depth to 0-1 range so we can compare them fairly."""
    d_min = depth.min()
    d_max = depth.max()
    if d_max - d_min < 1e-6:
        return np.zeros_like(depth)
    return (depth - d_min) / (d_max - d_min)

def compute_variance_map(depth_stack):
    """
    Compute pixel-wise variance across a stack of depth maps.
    This gives us the "Stability Map".
    """
    stack = np.array(depth_stack)
    variance = np.var(stack, axis=0)
    return variance

def run_analysis(data_dir, output_dir):
    # Check for GPU/MPS
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Initializing models on {device}...")
    
    da_model = DepthAnythingWrapper(device=device)
    midas_model = MidasWrapper(device=device)
    
    # We focus on Noise and Weather/Lighting for the stability test
    categories = ['noise', 'weather'] 
    
    print(f"Starting systematic analysis on: {categories}")
    
    for category in categories:
        cat_dir = os.path.join(data_dir, category)
        if not os.path.exists(cat_dir):
            print(f"Skipping {category} (not found)")
            continue
            
        for scene_name in os.listdir(cat_dir):
            scene_path = os.path.join(cat_dir, scene_name)
            if not os.path.isdir(scene_path):
                continue
                
            print(f"Processing Scene: {scene_name} ({category})")
            
            # Load all variations of this scene (e.g., 5%, 10%, 15% noise)
            images = sorted([f for f in os.listdir(scene_path) if f.lower().endswith(('.png', '.jpg'))])
            
            if not images:
                continue
            
            da_depths = []
            midas_depths = []
            
            for img_file in images:
                img_path = os.path.join(scene_path, img_file)
                
                # Run Inference
                try:
                    d_da = da_model.infer(img_path)
                    d_midas = midas_model.infer(img_path)
                    
                    # Store normalized result
                    da_depths.append(normalize_depth(d_da))
                    midas_depths.append(normalize_depth(d_midas))
                except Exception as e:
                    print(f"Inference failed for {img_file}: {e}")
                    continue
                
            if not da_depths:
                continue

            # This is the magic step: Comparing the variance
            da_var = compute_variance_map(da_depths)
            midas_var = compute_variance_map(midas_depths)
            
            # Plot the results
            plot_variance_report(da_depths, da_var, midas_depths, midas_var, category, scene_name, output_dir)

def plot_variance_report(da_depths, da_var, midas_depths, midas_var, category, scene_name, output_dir):
    """
    Generates a visual report.
    We plot the MEAN prediction (what the model usually sees) vs the VARIANCE (how unsure it is).
    """
    
    # Compute Mean Depths for visualization
    da_mean = np.mean(np.array(da_depths), axis=0)
    midas_mean = np.mean(np.array(midas_depths), axis=0)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Depth Anything Mean
    im1 = axes[0,0].imshow(da_mean, cmap='inferno')
    axes[0,0].set_title(f"Depth Anything V2 (Mean)", fontsize=12)
    axes[0,0].axis('off')
    plt.colorbar(im1, ax=axes[0,0], fraction=0.046, pad=0.04)
    
    # 2. Depth Anything Variance
    # We clip the scale using MiDaS as a reference so comparisons are fair
    v_max = np.percentile(midas_var, 95) 
    im2 = axes[0,1].imshow(da_var, cmap='magma', vmin=0, vmax=v_max)
    axes[0,1].set_title(f"DA V2 Instability (Red = High Variance)", fontsize=12, color='red')
    axes[0,1].axis('off')
    plt.colorbar(im2, ax=axes[0,1], fraction=0.046, pad=0.04)
    
    # 3. MiDaS Mean
    im3 = axes[1,0].imshow(midas_mean, cmap='inferno')
    axes[1,0].set_title(f"MiDaS v3.1 (Mean)", fontsize=12)
    axes[1,0].axis('off')
    plt.colorbar(im3, ax=axes[1,0], fraction=0.046, pad=0.04)
    
    # 4. MiDaS Variance
    im4 = axes[1,1].imshow(midas_var, cmap='magma', vmin=0, vmax=v_max)
    axes[1,1].set_title(f"MiDaS Instability (Red = High Variance)", fontsize=12, color='red')
    axes[1,1].axis('off')
    plt.colorbar(im4, ax=axes[1,1], fraction=0.046, pad=0.04)
    
    plt.suptitle(f"Systematic Stability Test: {scene_name} ({category})\nNote: Red areas show where the model struggles with noise.", fontsize=16)
    plt.tight_layout()
    
    out_path = os.path.join(output_dir, category, f"{scene_name}_variance_enhanced.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/systematic_v1", help="Input dataset directory")
    parser.add_argument("--output", default="results/systematic_v1", help="Output results directory")
    args = parser.parse_args()
    
    run_analysis(args.input, args.output)

if __name__ == "__main__":
    main()
