import cv2
import numpy as np
import os
import glob
import random

def apply_inversion(img):
    return cv2.bitwise_not(img)

def apply_rotation(img):
    return cv2.rotate(img, cv2.ROTATE_180)

def apply_noise(img):
    row, col, ch = img.shape
    mean = 0
    var = 0.01 * 255 # Adjust variance as needed
    sigma = var**0.5
    gauss = np.random.normal(mean, sigma, (row, col, ch))
    gauss = gauss.reshape(row, col, ch)
    noisy = img + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_occlusion(img):
    h, w, _ = img.shape
    # Create a black patch
    patch_size = min(h, w) // 4
    x = random.randint(0, w - patch_size)
    y = random.randint(0, h - patch_size)
    
    occluded = img.copy()
    occluded[y:y+patch_size, x:x+patch_size] = 0
    return occluded

def main():
    input_dir = "data/stress_test"
    output_dir = "data/adversarial"
    
    categories = ["mirrors", "glass", "sketches", "atmospheric"]
    transformations = {
        "inverted": apply_inversion,
        "rotated": apply_rotation,
        "noise": apply_noise,
        "occluded": apply_occlusion
    }
    
    for category in categories:
        input_cat_path = os.path.join(input_dir, category)
        if not os.path.exists(input_cat_path):
            continue
            
        image_paths = glob.glob(os.path.join(input_cat_path, "*.jpg"))
        
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"Failed to read {img_path}")
                continue
                
            for trans_name, trans_func in transformations.items():
                # Output structure: data/adversarial/<transformation>/<category>/<image>
                # Or maybe data/adversarial/<category>/<transformation>_<image>?
                # Let's go with data/adversarial/<transformation>/<category>/ to match the analysis script structure
                
                out_cat_dir = os.path.join(output_dir, trans_name, category)
                os.makedirs(out_cat_dir, exist_ok=True)
                
                processed_img = trans_func(img)
                
                out_path = os.path.join(out_cat_dir, filename)
                cv2.imwrite(out_path, processed_img)
                print(f"Generated {trans_name} version of {filename}")

if __name__ == "__main__":
    main()
