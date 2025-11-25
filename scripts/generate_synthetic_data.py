import numpy as np
import cv2
import os

def generate_synthetic_scene(width=640, height=480):
    # Create a blank depth map (far plane)
    depth = np.ones((height, width), dtype=np.float32) * 0.1
    
    # Create a blank RGB image
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:] = (135, 206, 235) # Sky blue background
    
    # Add a sphere
    center_x, center_y = width // 2, height // 2
    radius = 100
    y, x = np.ogrid[:height, :width]
    # Convert to full arrays for boolean indexing
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    
    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
    
    # Depth for sphere
    depth[mask] = 0.5 + 0.5 * np.sqrt(1 - ((x[mask] - center_x)**2 + (y[mask] - center_y)**2) / radius**2)
    rgb[mask] = (0, 0, 255) # Red sphere
    
    # Add a ground plane
    ground_y = height - 100
    depth[ground_y:, :] = np.linspace(0.2, 0.8, height - ground_y)[:, None]
    rgb[ground_y:, :] = (34, 139, 34) # Green ground
    
    return rgb, depth

if __name__ == "__main__":
    os.makedirs("examples", exist_ok=True)
    rgb, depth = generate_synthetic_scene()
    cv2.imwrite("examples/synthetic_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    # Save depth normalized to 0-255 for visualization
    depth_vis = (depth * 255).astype(np.uint8)
    cv2.imwrite("examples/synthetic_depth.png", depth_vis)
    print("Generated synthetic examples in examples/")
