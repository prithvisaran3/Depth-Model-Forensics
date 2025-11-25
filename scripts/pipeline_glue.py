import sys
import numpy as np
import cv2
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def main():
    if len(sys.argv) < 3:
        print("Usage: python pipeline_glue.py <depth_npy> <output_png>")
        sys.exit(1)
        
    depth_path = sys.argv[1]
    out_path = sys.argv[2]
    
    # Load depth
    depth_map = np.load(depth_path)
    
    # Process
    norm_depth = normalize_depth(depth_map)
    disparity = depth_to_disparity(norm_depth, max_disp=40)
    
    # Generate
    gen = StereogramGenerator()
    stereogram = gen.generate_stereogram(disparity, tile_width=100)
    
    # Save
    cv2.imwrite(out_path, cv2.cvtColor(stereogram, cv2.COLOR_RGB2BGR))
    print(f"Generated stereogram: {out_path}")

if __name__ == "__main__":
    main()
