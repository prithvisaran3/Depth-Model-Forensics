import sys
import os
import imageio.v2 as imageio
import cv2
import numpy as np

def main():
    # Paths to the images we generated in the "precise" and "reveal" steps
    # We'll use the precise one as the "clean" one because it has the best pattern
    # But we need a "reveal" version OF the precise one.
    # So let's regenerate both to be sure they match perfectly.
    
    from src.depth.disparity import normalize_depth, depth_to_disparity
    from src.stereo_generator.generator import StereogramGenerator
    
    depth_path = "results/my_test_run/depth.npy"
    if not os.path.exists(depth_path):
        print("Depth not found")
        return
        
    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    # 1. Quantize Depth (Same as precise)
    norm = normalize_depth(depth_map)
    levels = 8
    quantized_depth = np.round(norm * levels) / levels
    
    # 2. Use Original Image as Texture (Textured Stereogram)
    # This preserves the colors of the original object
    img_path = "examples/easy_chair.png"
    if os.path.exists(img_path):
        original_img = cv2.imread(img_path)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        # Resize to (tile_width, height) to use as the repeating pattern
        # This makes the stereogram look like the original image colors
        tile_width = 140
        h, w = depth_map.shape
        pattern = cv2.resize(original_img, (tile_width, h))
    else:
        # Fallback
        tile_width = 140
        pattern_h = 100
        pattern = np.zeros((pattern_h, tile_width, 3), dtype=np.uint8)
        cv2.randu(pattern, 0, 255)

    gen = StereogramGenerator()
    # Increase depth even more as requested ("increase height")
    disp = depth_to_disparity(quantized_depth, max_disp=100)
    
    # Generate Clean
    sg_clean = gen.generate_stereogram(disp, pattern=pattern, tile_width=tile_width)
    
    # Generate Reveal (Overlay edges)
    norm_uint8 = (quantized_depth * 255).astype(np.uint8)
    edges = cv2.Canny(norm_uint8, 50, 150)
    kernel = np.ones((3,3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)
    
    sg_reveal = sg_clean.copy()
    # Darken slightly
    sg_reveal = (sg_reveal * 0.6).astype(np.uint8)
    # Red edges
    sg_reveal[edges_dilated > 0] = [255, 0, 0] # RGB Red
    
    # Add guide dots to both
    h, w = sg_clean.shape[:2]
    center_x = w // 2
    for img in [sg_clean, sg_reveal]:
        cv2.circle(img, (center_x - tile_width // 2, 30), 10, (255, 0, 0), -1)
        cv2.circle(img, (center_x + tile_width // 2, 30), 10, (255, 0, 0), -1)
        
    # Create GIF
    # Sequence: Reveal (2s) -> Clean (5s) -> Repeat
    frames = []
    # 10 frames of reveal (at 5fps = 2s)
    for _ in range(10):
        frames.append(sg_reveal)
    # 25 frames of clean (at 5fps = 5s)
    for _ in range(25):
        frames.append(sg_clean)
        
    out_gif = os.path.join(base_dir, "training_animation.gif")
    imageio.mimsave(out_gif, frames, fps=5)
    print(f"Saved {out_gif}")

if __name__ == "__main__":
    main()
