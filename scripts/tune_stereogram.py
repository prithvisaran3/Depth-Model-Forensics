import sys
import os
import numpy as np
import cv2
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/tune_stereogram.py <path_to_depth_npy>")
        return

    depth_path = sys.argv[1]
    if not os.path.exists(depth_path):
        print(f"File not found: {depth_path}")
        return

    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    gen = StereogramGenerator()
    
    # Variation 1: Standard (Wall-eyed)
    print("Generating Standard (Wall-eyed)...")
    norm = normalize_depth(depth_map)
    disp = depth_to_disparity(norm, max_disp=40)
    sg = gen.generate_stereogram(disp, tile_width=120)
    cv2.imwrite(os.path.join(base_dir, "stereogram_standard.png"), cv2.cvtColor(sg, cv2.COLOR_RGB2BGR))
    
    # Variation 2: Inverted Depth (Cross-eyed or just flipped depth map)
    print("Generating Inverted Depth...")
    norm_inv = 1.0 - norm
    disp_inv = depth_to_disparity(norm_inv, max_disp=40)
    sg_inv = gen.generate_stereogram(disp_inv, tile_width=120)
    cv2.imwrite(os.path.join(base_dir, "stereogram_inverted.png"), cv2.cvtColor(sg_inv, cv2.COLOR_RGB2BGR))
    
    # Variation 3: High Depth (Stronger pop)
    print("Generating High Depth...")
    disp_high = depth_to_disparity(norm, max_disp=60)
    sg_high = gen.generate_stereogram(disp_high, tile_width=120)
    cv2.imwrite(os.path.join(base_dir, "stereogram_high_depth.png"), cv2.cvtColor(sg_high, cv2.COLOR_RGB2BGR))

    print("Done! Check the folder for variations.")

if __name__ == "__main__":
    main()
