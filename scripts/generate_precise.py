import sys
import os
import numpy as np
import cv2
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def main():
    depth_path = "results/easy_test/depth.npy"
    if not os.path.exists(depth_path):
        print(f"File not found: {depth_path}")
        return

    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    # 1. Normalize
    norm = normalize_depth(depth_map)
    
    # 2. Quantize Depth
    # This forces the depth into distinct "layers" (like cardboard cutouts).
    # This creates SHARP edges which are much easier for the brain to lock onto
    # than smooth gradients.
    levels = 8
    quantized_depth = np.round(norm * levels) / levels
    
    # 3. High Contrast Pattern
    # A fine-grained, high-contrast pattern is best for detail.
    tile_width = 140 # Wider tile = easier to diverge eyes for some
    pattern_h = 100
    pattern = np.zeros((pattern_h, tile_width, 3), dtype=np.uint8)
    
    # Fill with random noise but ensure high contrast
    noise = np.random.randint(0, 2, (pattern_h, tile_width), dtype=np.uint8) * 255
    pattern[:, :, 0] = noise
    pattern[:, :, 1] = noise
    pattern[:, :, 2] = noise
    
    # Add some color noise on top for aesthetic, but keep luminance high contrast
    color_noise = np.random.randint(0, 256, (pattern_h, tile_width, 3), dtype=np.uint8)
    pattern = cv2.addWeighted(pattern, 0.7, color_noise, 0.3, 0)

    print("Generating Precise Quantized Stereogram...")
    gen = StereogramGenerator()
    
    # Use slightly higher disparity for distinct separation
    disp = depth_to_disparity(quantized_depth, max_disp=50)
    
    sg = gen.generate_stereogram(disp, pattern=pattern, tile_width=tile_width)
    
    # Add guide dots (Essential for beginners)
    h, w = sg.shape[:2]
    center_x = w // 2
    cv2.circle(sg, (center_x - tile_width // 2, 30), 10, (0, 0, 255), -1) # Red dots
    cv2.circle(sg, (center_x + tile_width // 2, 30), 10, (0, 0, 255), -1)
    
    out_path = os.path.join(base_dir, "stereogram_precise.png")
    cv2.imwrite(out_path, cv2.cvtColor(sg, cv2.COLOR_RGB2BGR))
    
    # Also save the quantized depth for inspection
    depth_vis = (quantized_depth * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(base_dir, "depth_quantized.png"), depth_vis)
    
    print(f"Saved {out_path}")
    print(f"Saved {os.path.join(base_dir, 'depth_quantized.png')}")

if __name__ == "__main__":
    main()
