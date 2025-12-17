"""
Systematic Stress Test Data Generator
-------------------------------------
For our final project, we needed a way to prove that model failures weren't just random flukes.
This script generates a "Systematic Stress Test" dataset by applying controlled variations 
(Rotation, Noise, Lighting, etc.) to our base images.

We use this to measure "Model Stability" - does the model fail consistently?

Authors: Prithvi Saran Sathyasaran & Roshini Venkateswaran
"""

import cv2
import numpy as np
import os
import argparse
import random
from tqdm import tqdm

def rotate_image(image, angle):
    """
    Rotates the image. We strictly use valid padding (reflection) to avoid black borders
    that might confuse the model.
    """
    if angle == 0:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Adjust the bounding box so we don't lose the corners of the image
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    return cv2.warpAffine(image, M, (new_w, new_h), borderMode=cv2.BORDER_REFLECT)

def add_noise(image, intensity=0.05):
    """
    Simulates sensor noise (ISO grain).
    Real-world cameras are never perfect, so we test if the model is robust to grain.
    intensity: Variance scale.
    """
    row, col, ch = image.shape
    mean = 0
    sigma = intensity * 255
    gauss = np.random.normal(mean, sigma, (row, col, ch))
    noisy = image + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def adjust_brightness(image, factor=1.0):
    """
    Simulates different lighting conditions (Day/Night/Overcast).
    """
    img_float = image.astype(np.float32)
    img_adjusted = img_float * factor
    return np.clip(img_adjusted, 0, 255).astype(np.uint8)

def invert_colors(image):
    """
    Adversarial Attack: Invert colors.
    If the model thinks "Blue = Sky", this will break it.
    """
    return cv2.bitwise_not(image)

def apply_occlusion(image):
    """
    Simulates an object blocking the camera view (Robustness check).
    """
    h, w, _ = image.shape
    patch_size = min(h, w) // 4
    x = random.randint(0, w - patch_size)
    y = random.randint(0, h - patch_size)
    
    occluded = image.copy()
    occluded[y:y+patch_size, x:x+patch_size] = 0
    return occluded

def main():
    parser = argparse.ArgumentParser(description="Generate comprehensive forensic stress test dataset.")
    parser.add_argument("--input", type=str, required=True, help="Path to input directory containing base images.")
    parser.add_argument("--output", type=str, required=True, help="Path to output directory.")
    parser.add_argument("--all", action='store_true', help="Run all generation modes.")
    
    args = parser.parse_args()
    
    print(f"Scanning for images in {args.input}...")
    image_files = []
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
                
    if not image_files:
        print("No images found! Check input path.")
        return
        
    print(f"Found {len(image_files)} base images. Starting stress test generation...")
    
    for img_path in tqdm(image_files, desc="Processing Images"):
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        # 1. Rotations
        # We rotate the image 360 degrees to check for orientation bias
        rot_dir = os.path.join(args.output, "rotations", name)
        os.makedirs(rot_dir, exist_ok=True)
        for angle in range(0, 360, 15):
            rotated = rotate_image(img, angle)
            cv2.imwrite(os.path.join(rot_dir, f"{name}_rot_{angle:03d}{ext}"), rotated)

        # 2. Noise Levels
        # Testing stability: Does the depth map flicker when we add noise?
        noise_dir = os.path.join(args.output, "noise", name)
        os.makedirs(noise_dir, exist_ok=True)
        for intensity in [0.0, 0.05, 0.1, 0.15, 0.2]:
            noisy = add_noise(img, intensity)
            cv2.imwrite(os.path.join(noise_dir, f"{name}_noise_{int(intensity*100):02d}{ext}"), noisy)
            
        # 3. Weather/Lighting
        # Testing robustness to brightness changes
        light_dir = os.path.join(args.output, "weather", name)
        os.makedirs(light_dir, exist_ok=True)
        for factor in [0.5, 0.75, 1.0, 1.25, 1.5]:
            bright = adjust_brightness(img, factor)
            cv2.imwrite(os.path.join(light_dir, f"{name}_bright_{int(factor*100):03d}{ext}"), bright)

        # 4. Adversarial Attacks
        adv_dir = os.path.join(args.output, "adversarial", name)
        os.makedirs(adv_dir, exist_ok=True)
        
        inverted = invert_colors(img)
        cv2.imwrite(os.path.join(adv_dir, f"{name}_inverted{ext}"), inverted)
        
        occluded = apply_occlusion(img)
        cv2.imwrite(os.path.join(adv_dir, f"{name}_occluded{ext}"), occluded)

    print("Success! Dataset generated.")

if __name__ == "__main__":
    main()
