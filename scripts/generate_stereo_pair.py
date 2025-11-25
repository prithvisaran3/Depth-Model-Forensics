import numpy as np
import cv2
import os

def main():
    img_path = "examples/easy_chair.png"
    depth_path = "results/my_test_run/depth.npy"
    
    if not os.path.exists(img_path) or not os.path.exists(depth_path):
        print("Files not found")
        return
        
    img = cv2.imread(img_path)
    depth = np.load(depth_path)
    
    h, w = img.shape[:2]
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h))
        
    # Normalize depth
    d_min = depth.min()
    d_max = depth.max()
    norm_depth = (depth - d_min) / (d_max - d_min)
    
    # Create Left and Right views
    # For Cross-View: Left Image is on the Right, Right Image is on the Left.
    # But let's just make a standard pair and tell them how to view it.
    
    # Shift amount
    max_shift = 30
    
    left_view = np.zeros_like(img)
    right_view = np.zeros_like(img)
    
    # Simple warping
    for y in range(h):
        for x in range(w):
            d = norm_depth[y, x]
            shift = int(d * max_shift)
            
            # Left View: Shift right (objects move right as we move left)
            # Right View: Shift left
            
            # Actually, let's just keep center and shift L/R
            # Left eye sees object shifted right relative to background
            
            # Let's use a simple approach:
            # Left Image: Shift pixels right by shift/2
            # Right Image: Shift pixels left by shift/2
            
            s2 = shift // 2
            
            # Left
            if x + s2 < w:
                left_view[y, x + s2] = img[y, x]
            
            # Right
            if x - s2 >= 0:
                right_view[y, x - s2] = img[y, x]
                
    # Fill holes (simple inpainting or just stretching)
    # For this demo, black holes are fine, or we can just use the original as one eye
    # Let's try: Left = Original, Right = Shifted Left
    
    right_view_simple = np.zeros_like(img)
    for y in range(h):
        for x in range(w):
            d = norm_depth[y, x]
            shift = int(d * max_shift)
            if x - shift >= 0:
                right_view_simple[y, x - shift] = img[y, x]
                
    # Combine Side-by-Side
    # Cross-View: Right Image | Left Image
    # Parallel-View: Left Image | Right Image
    
    # Let's make a Cross-View (Right | Left)
    # Because crossing eyes is easier for many.
    
    # Left Eye Image (Original)
    L = img
    # Right Eye Image (Shifted)
    R = right_view_simple
    
    # Cross View: Place R on Left, L on Right
    cross_view = np.hstack((L, R))
    
    # Parallel View: Place L on Left, R on Right
    parallel_view = np.hstack((R, L)) # Wait, if R is shifted left, it's the right eye view?
    # If object shifts left, it means we moved right. So R is the view from the right.
    # Correct.
    
    # Add guide dots
    # Center of left half, Center of right half
    h, w_total, _ = cross_view.shape
    w_half = w_total // 2
    cv2.circle(cross_view, (w_half // 2, h // 2), 10, (0, 0, 255), -1)
    cv2.circle(cross_view, (w_half + w_half // 2, h // 2), 10, (0, 0, 255), -1)
    
    cv2.imwrite("results/my_test_run/stereo_cross_view.png", cross_view)
    print("Saved results/my_test_run/stereo_cross_view.png")

if __name__ == "__main__":
    main()
