import sys
import os
import numpy as np
import cv2
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def create_texture(width, height):
    # Create a nice tileable texture (e.g. circles)
    texture = np.zeros((height, width, 3), dtype=np.uint8)
    texture[:] = (200, 200, 200) # Light gray background
    
    # Add random colorful circles
    for _ in range(50):
        x = np.random.randint(0, width)
        y = np.random.randint(0, height)
        radius = np.random.randint(2, 8)
        color = np.random.randint(0, 255, 3).tolist()
        cv2.circle(texture, (x, y), radius, color, -1)
        
    return texture

def main():
    # Use the easy test run output
    depth_path = "results/easy_test/depth.npy"
    if not os.path.exists(depth_path):
        print(f"File not found: {depth_path}")
        return

    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    gen = StereogramGenerator()
    
    # Create a pleasant texture pattern
    tile_width = 100
    pattern = create_texture(tile_width, 100) # 100px height strip
    
    print("Generating Optimized Stereogram...")
    norm = normalize_depth(depth_map)
    # Slightly higher disparity for easier lock, but not too high
    disp = depth_to_disparity(norm, max_disp=35) 
    
    # Generate with texture
    # Note: The generator currently tiles the pattern blindly if provided.
    # We need to ensure the pattern passed to generate_stereogram is handled correctly.
    # The current implementation:
    # if pattern is not None: stereogram = np.tile(pattern, ...)
    # This just initializes the background. The constraint solving copies pixels.
    # So if we initialize with a tiled pattern, the constraint solver will shuffle it 
    # to satisfy depth. This works for random dot stereograms.
    
    sg = gen.generate_stereogram(disp, pattern=pattern, tile_width=tile_width)
    
    out_path = os.path.join(base_dir, "stereogram_optimized.png")
    cv2.imwrite(out_path, cv2.cvtColor(sg, cv2.COLOR_RGB2BGR))
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
