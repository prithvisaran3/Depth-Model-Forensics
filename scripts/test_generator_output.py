import numpy as np
import cv2
import os
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def main():
    # Load synthetic depth
    depth_path = "results/synthetic_depth.npy"
    if not os.path.exists(depth_path):
        print("Synthetic depth not found, skipping.")
        return

    depth_map = np.load(depth_path)
    
    # Normalize and convert to disparity
    # Assume depth_map is inverse depth (MiDaS style)
    norm_depth = normalize_depth(depth_map)
    disparity = depth_to_disparity(norm_depth, max_disp=40, min_disp=0)
    
    # Generate stereogram
    gen = StereogramGenerator()
    stereogram = gen.generate_stereogram(disparity, tile_width=100)
    
    # Save
    os.makedirs("results", exist_ok=True)
    cv2.imwrite("results/synthetic_stereogram.png", cv2.cvtColor(stereogram, cv2.COLOR_RGB2BGR))
    print("Saved results/synthetic_stereogram.png")

if __name__ == "__main__":
    main()
