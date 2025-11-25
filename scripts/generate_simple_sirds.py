import numpy as np
import cv2
import os

def generate_sirds(depth_map, pattern, invert=False):
    h, w = depth_map.shape
    ph, pw, _ = pattern.shape
    
    # Normalize depth to 0..1
    d_min = depth_map.min()
    d_max = depth_map.max()
    norm_depth = (depth_map - d_min) / (d_max - d_min)
    
    if invert:
        norm_depth = 1.0 - norm_depth
        
    # Parameters
    # separation factor: controls how much depth affects shift
    # Typical values: 1/2 to 1/3 of tile width
    # We want max disparity to be around 20-30 pixels for a 100px tile
    max_depth_factor = 0.3 
    
    out = np.zeros_like(pattern)
    # Resize output to match depth map size (tiling pattern vertically if needed)
    # Actually, let's just make the output the same size as depth map
    out = np.zeros((h, w, 3), dtype=np.uint8)
    
    # We process row by row
    for y in range(h):
        # Get pattern row (wrap around)
        pat_row = pattern[y % ph]
        
        for x in range(w):
            # Calculate shift based on depth
            # Depth 0 (far) -> Shift = 0 (relative to tile) -> repeats every pw
            # Depth 1 (close) -> Shift = max_disp
            
            # Standard formula:
            # separation = pw - (depth * factor)
            # If depth is 0, sep = pw. Pixel x copies x - pw.
            # If depth is 1, sep = pw - factor. Pixel x copies x - (pw - factor).
            
            d = norm_depth[y, x]
            separation = int(pw * (1 - (d * max_depth_factor)))
            
            if x < separation:
                # Left edge: just copy pattern
                out[y, x] = pat_row[x % pw]
            else:
                # Look back
                out[y, x] = out[y, x - separation]
                
    return out

def main():
    depth_path = "results/my_test_run/depth.npy"
    if not os.path.exists(depth_path):
        print("Depth not found")
        return
        
    depth_map = np.load(depth_path)
    base_dir = os.path.dirname(depth_path)
    
    # Create a nice high contrast pattern
    tile_width = 140
    pattern = np.zeros((100, tile_width, 3), dtype=np.uint8)
    # Random noise
    cv2.randu(pattern, 0, 255)
    # Add some structure (circles)
    for _ in range(20):
        cx = np.random.randint(0, tile_width)
        cy = np.random.randint(0, 100)
        color = np.random.randint(0, 255, 3).tolist()
        cv2.circle(pattern, (cx, cy), 5, color, -1)
        
    print("Generating Simple SIRDS (Normal)...")
    sirds_normal = generate_sirds(depth_map, pattern, invert=False)
    
    print("Generating Simple SIRDS (Inverted)...")
    sirds_inverted = generate_sirds(depth_map, pattern, invert=True)
    
    # Add guide dots
    for img in [sirds_normal, sirds_inverted]:
        h, w = img.shape[:2]
        cx = w // 2
        cv2.circle(img, (cx - tile_width//2, 20), 10, (0,0,0), -1)
        cv2.circle(img, (cx + tile_width//2, 20), 10, (0,0,0), -1)

    cv2.imwrite(os.path.join(base_dir, "sirds_new_normal.png"), sirds_normal)
    cv2.imwrite(os.path.join(base_dir, "sirds_new_inverted.png"), sirds_inverted)
    print("Done.")

if __name__ == "__main__":
    main()
