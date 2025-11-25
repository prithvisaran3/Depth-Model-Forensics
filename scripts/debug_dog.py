import numpy as np
import cv2
import os
from src.depth.disparity import normalize_depth, depth_to_disparity
from src.stereo_generator.generator import StereogramGenerator

def generate_cross_view(img_path, depth_map, out_path):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    # Resize depth to match image
    if depth_map.shape != (h, w):
        depth_map = cv2.resize(depth_map, (w, h))
        
    # Normalize
    d_min = depth_map.min()
    d_max = depth_map.max()
    norm = (depth_map - d_min) / (d_max - d_min)
    
    # Create Cross-View Pair
    # Right Eye View (on Left) | Left Eye View (on Right)
    max_shift = 30
    
    # Simple shift logic
    left_eye_view = img.copy() # Base
    right_eye_view = np.zeros_like(img)
    
    for y in range(h):
        for x in range(w):
            d = norm[y, x]
            shift = int(d * max_shift)
            if x - shift >= 0:
                right_eye_view[y, x - shift] = img[y, x]
                
    # Cross View: Right Eye Image | Left Eye Image
    pair = np.hstack((right_eye_view, left_eye_view))
    
    # Add dots
    ph, pw, _ = pair.shape
    cv2.circle(pair, (pw//4, ph//2), 10, (0,0,255), -1)
    cv2.circle(pair, (3*pw//4, ph//2), 10, (0,0,255), -1)
    
    cv2.imwrite(out_path, pair)
    print(f"Saved {out_path}")

def main():
    base_dir = "results/animatedDog"
    depth_path = os.path.join(base_dir, "depth.npy")
    img_path = "examples/animated_dog.jpg"
    
    if not os.path.exists(depth_path):
        print(f"Depth not found: {depth_path}")
        return
        
    depth_map = np.load(depth_path)
    
    # 1. Generate Cross-View Pair (Since this worked for the chair)
    generate_cross_view(img_path, depth_map, os.path.join(base_dir, "dog_cross_view.png"))
    
    # 2. Generate Inverted Stereogram (For Cross-Eyed Viewing)
    # If the user merges dots by crossing eyes, they need an INVERTED stereogram
    # to see the shape pop OUT. Otherwise it pops IN.
    print("Generating Inverted Stereogram...")
    gen = StereogramGenerator()
    norm = normalize_depth(depth_map)
    
    # Invert depth for cross-eyed viewing
    norm_inverted = 1.0 - norm
    
    # Use a high contrast pattern
    tile_width = 140
    pattern = np.zeros((100, tile_width, 3), dtype=np.uint8)
    cv2.randu(pattern, 0, 255)
    
    disp = depth_to_disparity(norm_inverted, max_disp=50)
    sg_inverted = gen.generate_stereogram(disp, pattern=pattern, tile_width=tile_width)
    
    # Add guide dots
    h, w = sg_inverted.shape[:2]
    cv2.circle(sg_inverted, (w//2 - tile_width//2, 30), 10, (0,0,0), -1)
    cv2.circle(sg_inverted, (w//2 + tile_width//2, 30), 10, (0,0,0), -1)
    
    cv2.imwrite(os.path.join(base_dir, "stereogram_inverted_for_crosseye.png"), cv2.cvtColor(sg_inverted, cv2.COLOR_RGB2BGR))
    print(f"Saved {os.path.join(base_dir, 'stereogram_inverted_for_crosseye.png')}")

if __name__ == "__main__":
    main()
