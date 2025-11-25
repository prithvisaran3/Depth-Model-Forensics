import numpy as np
import cv2
import os
import imageio.v2 as imageio

def shift_image(img, depth, shift_amount):
    h, w, c = img.shape
    out = np.zeros_like(img)
    
    # Normalize depth
    d_min = depth.min()
    d_max = depth.max()
    norm_depth = (depth - d_min) / (d_max - d_min)
    
    # Shift pixels based on depth
    # Closer pixels (val=1) shift more
    for y in range(h):
        for x in range(w):
            d = norm_depth[y, x]
            # Calculate shift
            # We shift horizontally. 
            # shift_amount is max shift for closest object.
            shift = int(d * shift_amount)
            
            src_x = x - shift
            if 0 <= src_x < w:
                out[y, x] = img[y, src_x]
                
    return out

def main():
    # Use the easy chair image and depth
    img_path = "examples/easy_chair.png"
    depth_path = "results/my_test_run/depth.npy"
    
    if not os.path.exists(img_path) or not os.path.exists(depth_path):
        print("Files not found")
        return
        
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    depth = np.load(depth_path)
    
    # Resize depth to match image if needed
    h, w = img.shape[:2]
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h))
        
    frames = []
    # Create a loop of shifts: 0 -> 10 -> 0 -> -10 -> 0
    max_shift = 20
    steps = 10
    
    # Center to Right
    for i in range(steps):
        s = (i / steps) * max_shift
        frames.append(shift_image(img, depth, s))
        
    # Right to Center
    for i in range(steps):
        s = max_shift - ((i / steps) * max_shift)
        frames.append(shift_image(img, depth, s))
        
    # Center to Left
    for i in range(steps):
        s = -((i / steps) * max_shift)
        frames.append(shift_image(img, depth, s))
        
    # Left to Center
    for i in range(steps):
        s = -max_shift + ((i / steps) * max_shift)
        frames.append(shift_image(img, depth, s))
        
    out_path = "results/my_test_run/wiggle_3d.gif"
    imageio.mimsave(out_path, frames, fps=15)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
