import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.depth_anything import DepthAnythingWrapper
from src.models.midas import MidasWrapper

def normalize_depth(depth):
    """Normalize depth to 0-1 range for visualization."""
    return (depth - depth.min()) / (depth.max() - depth.min())

def plot_depth_histogram(image_name, depth_midas, depth_da, output_path):
    plt.figure(figsize=(10, 5))
    
    d_midas_norm = normalize_depth(depth_midas)
    d_da_norm = normalize_depth(depth_da)
    
    plt.hist(d_midas_norm.flatten(), bins=50, alpha=0.5, label='MiDaS', color='blue', density=True)
    plt.hist(d_da_norm.flatten(), bins=50, alpha=0.5, label='Depth Anything V2', color='orange', density=True)
    
    plt.title(f"Depth Distribution: {image_name}")
    plt.xlabel("Relative Depth (0=Far, 1=Near)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(output_path)
    plt.close()

def save_comparison(image_path, depth_midas, depth_da, output_path):
    """Saves a side-by-side comparison: RGB | MiDaS | Depth Anything"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Normalize and colormap depth maps
    d_midas_norm = normalize_depth(depth_midas)
    d_da_norm = normalize_depth(depth_da)
    
    # Apply inferno colormap (standard for depth)
    d_midas_colored = plt.cm.inferno(d_midas_norm)[:, :, :3] # Drop alpha
    d_da_colored = plt.cm.inferno(d_da_norm)[:, :, :3]
    
    # Convert to uint8 0-255
    d_midas_colored = (d_midas_colored * 255).astype(np.uint8)
    d_da_colored = (d_da_colored * 255).astype(np.uint8)
    
    # Resize depth maps to match image size if needed (should match from inference, but safety check)
    if d_midas_colored.shape[:2] != img.shape[:2]:
        d_midas_colored = cv2.resize(d_midas_colored, (img.shape[1], img.shape[0]))
    if d_da_colored.shape[:2] != img.shape[:2]:
        d_da_colored = cv2.resize(d_da_colored, (img.shape[1], img.shape[0]))
        
    # Concatenate horizontally
    comparison = np.hstack((img, d_midas_colored, d_da_colored))
    
    # Add labels (hacky way with cv2.putText or just save raw)
    # Let's use matplotlib for cleaner labelling
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(d_midas_colored)
    plt.title("MiDaS v3.1")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(d_da_colored)
    plt.title("Depth Anything V2")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

import argparse

def main():
    parser = argparse.ArgumentParser(description="Run depth estimation analysis.")
    parser.add_argument("--input", type=str, default="data/stress_test", help="Input directory containing category subdirectories")
    parser.add_argument("--output", type=str, default="results", help="Output directory for results")
    args = parser.parse_args()

    data_dir = args.input
    results_dir = args.output
    
    # Initialize models
    da_model = DepthAnythingWrapper(device="cpu")
    midas_model = MidasWrapper(device="cpu")
    
    # Walk through the input directory to find all subdirectories (categories)
    # This supports nested structures like data/adversarial/inverted/mirrors
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                
                # Determine relative path to maintain structure in results
                rel_path = os.path.relpath(root, data_dir)
                res_cat_path = os.path.join(results_dir, rel_path)
                os.makedirs(res_cat_path, exist_ok=True)
                
                filename = os.path.basename(img_path)
                name_no_ext = os.path.splitext(filename)[0]
                print(f"Analyzing {os.path.join(rel_path, filename)}...")
                
                try:
                    depth_da = da_model.infer(img_path)
                    depth_midas = midas_model.infer(img_path)
                    
                    # Save Histogram
                    hist_path = os.path.join(res_cat_path, f"{name_no_ext}_hist.png")
                    plot_depth_histogram(filename, depth_midas, depth_da, hist_path)
                    
                    # Save Comparison
                    comp_path = os.path.join(res_cat_path, f"{name_no_ext}_compare.png")
                    save_comparison(img_path, depth_midas, depth_da, comp_path)
                    
                except Exception as e:
                    print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
