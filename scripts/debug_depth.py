import cv2
import numpy as np
import os
import sys

def main():
    depth_path = "results/my_test_run/depth.npy"
    if not os.path.exists(depth_path):
        print("Depth map not found.")
        return

    depth = np.load(depth_path)
    
    # Normalize
    d_min = depth.min()
    d_max = depth.max()
    norm = (depth - d_min) / (d_max - d_min)
    
    # Save a high-contrast version
    # Thresholding to separate foreground (parrot) from background
    # Assuming parrot is closer (higher value)
    threshold = np.percentile(norm, 60) # Keep top 40% as foreground
    mask = norm > threshold
    
    simple_depth = np.zeros_like(norm)
    simple_depth[mask] = 1.0
    simple_depth[~mask] = 0.1 # Background far away
    
    # Save for inspection
    cv2.imwrite("results/my_test_run/depth_debug_high_contrast.png", (simple_depth * 255).astype(np.uint8))
    print("Saved results/my_test_run/depth_debug_high_contrast.png")
    
    # Also generate a stereogram from this simple depth
    from src.depth.disparity import depth_to_disparity
    from src.stereo_generator.generator import StereogramGenerator
    
    gen = StereogramGenerator()
    disp = depth_to_disparity(simple_depth, max_disp=40)
    
    # Use a simple texture
    tile_width = 120
    texture = np.zeros((100, tile_width, 3), dtype=np.uint8)
    texture[:] = (200, 200, 200)
    # Add some big distinct shapes
    cv2.circle(texture, (30, 50), 10, (255, 0, 0), -1)
    cv2.circle(texture, (90, 50), 10, (0, 0, 255), -1)
    
    sg = gen.generate_stereogram(disp, pattern=texture, tile_width=tile_width)
    
    # Add guide dots
    h, w = sg.shape[:2]
    cv2.circle(sg, (w//2 - tile_width//2, 20), 8, (0,0,0), -1)
    cv2.circle(sg, (w//2 + tile_width//2, 20), 8, (0,0,0), -1)
    
    cv2.imwrite("results/my_test_run/stereogram_simple_shape.png", cv2.cvtColor(sg, cv2.COLOR_RGB2BGR))
    print("Saved results/my_test_run/stereogram_simple_shape.png")

if __name__ == "__main__":
    sys.path.append(os.getcwd())
    main()
