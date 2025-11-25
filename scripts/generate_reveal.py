import sys
import os
import numpy as np
import cv2
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def main():
    # Use the easy test run output
    depth_path = "results/easy_test/depth.npy"
    if not os.path.exists(depth_path):
        print(f"File not found: {depth_path}")
        return

    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    # Generate the stereogram again to be sure
    gen = StereogramGenerator()
    norm = normalize_depth(depth_map)
    disp = depth_to_disparity(norm, max_disp=40)
    
    # Create a clean texture
    tile_width = 100
    texture = np.zeros((100, tile_width, 3), dtype=np.uint8)
    texture[:] = (220, 220, 220)
    # Add high contrast random dots
    for _ in range(200):
        x = np.random.randint(0, tile_width)
        y = np.random.randint(0, 100)
        color = np.random.randint(0, 150, 3).tolist() # Dark dots
        cv2.circle(texture, (x, y), 3, color, -1)
        
    sg = gen.generate_stereogram(disp, pattern=texture, tile_width=tile_width)
    
    # Create the "Reveal" image
    # Overlay the depth map edges on the stereogram
    norm_uint8 = (norm * 255).astype(np.uint8)
    edges = cv2.Canny(norm_uint8, 50, 150)
    
    # Dilate edges to make them visible
    kernel = np.ones((3,3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)
    
    # Create an overlay: Stereogram dimmed, with bright red edges
    reveal = sg.copy()
    # Darken
    reveal = (reveal * 0.7).astype(np.uint8)
    # Add red edges
    reveal[edges_dilated > 0] = [0, 0, 255] # BGR red
    
    # Add guide dots to both
    h, w = sg.shape[:2]
    cv2.circle(sg, (w//2 - tile_width//2, 20), 8, (0,0,0), -1)
    cv2.circle(sg, (w//2 + tile_width//2, 20), 8, (0,0,0), -1)
    
    cv2.circle(reveal, (w//2 - tile_width//2, 20), 8, (0,0,0), -1)
    cv2.circle(reveal, (w//2 + tile_width//2, 20), 8, (0,0,0), -1)

    # Save
    cv2.imwrite(os.path.join(base_dir, "stereogram_clean.png"), cv2.cvtColor(sg, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(base_dir, "stereogram_reveal.png"), cv2.cvtColor(reveal, cv2.COLOR_RGB2BGR))
    
    print("Saved results/easy_test/stereogram_clean.png")
    print("Saved results/easy_test/stereogram_reveal.png")

if __name__ == "__main__":
    main()
