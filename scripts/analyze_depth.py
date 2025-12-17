"""
Basic Depth Analysis
--------------------
This is our simple script for Part I-IV of the blog.
It runs the models on a single image and generates:
1. Side-by-side comparison
2. Histogram of depth distribution

Author: Prithvi Saran Sathyasaran
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import sys
import torch

# Add src path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.models.depth_anything import DepthAnythingWrapper
    from src.models.midas import MidasWrapper
except ImportError:
    print("Failed to import model wrappers.")
    sys.exit(1)

def normalize_depth(depth):
    return (depth - depth.min()) / (depth.max() - depth.min())

def plot_depth_histogram(image_name, depth_midas, depth_da, output_path):
    plt.figure(figsize=(10, 5))
    
    d_midas_norm = normalize_depth(depth_midas)
    d_da_norm = normalize_depth(depth_da)
    
    plt.hist(d_midas_norm.flatten(), bins=50, alpha=0.5, label='MiDaS v3.1', color='blue', density=True)
    plt.hist(d_da_norm.flatten(), bins=50, alpha=0.5, label='Depth Anything V2', color='orange', density=True)
    
    plt.title(f"Depth Distribution: {image_name}")
    plt.xlabel("Relative Depth (0=Far, 1=Near)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(output_path)
    plt.close()

def save_comparison(image_path, depth_midas, depth_da, output_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    d_midas_norm = normalize_depth(depth_midas)
    d_da_norm = normalize_depth(depth_da)
    
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(d_midas_norm, cmap='inferno')
    plt.title("MiDaS v3.1")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(d_da_norm, cmap='inferno')
    plt.title("Depth Anything V2")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Run basic depth comparison and histogram analysis.")
    parser.add_argument("--input", type=str, default="data/stress_test", help="Input directory")
    parser.add_argument("--output", type=str, default="results", help="Output results directory")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    da_model = DepthAnythingWrapper(device=device)
    midas_model = MidasWrapper(device=device)
    
    # Walk through comparison categories
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                
                rel_path = os.path.relpath(root, args.input)
                res_cat_path = os.path.join(args.output, rel_path)
                os.makedirs(res_cat_path, exist_ok=True)
                
                filename = os.path.basename(img_path)
                name_no_ext = os.path.splitext(filename)[0]
                print(f"Analyzing {os.path.join(rel_path, filename)}...")
                
                try:
                    depth_da = da_model.infer(img_path)
                    depth_midas = midas_model.infer(img_path)
                    
                    hist_path = os.path.join(res_cat_path, f"{name_no_ext}_hist.png")
                    plot_depth_histogram(filename, depth_midas, depth_da, hist_path)
                    
                    comp_path = os.path.join(res_cat_path, f"{name_no_ext}_compare.png")
                    save_comparison(img_path, depth_midas, depth_da, comp_path)
                    
                except Exception as e:
                    print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
