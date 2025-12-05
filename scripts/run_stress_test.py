import sys
import os
import glob
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.depth_anything import DepthAnythingWrapper
from src.models.midas import MidasWrapper
from src.utils.viz import save_comparison

def main():
    # Setup paths
    data_dir = "data/stress_test"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize models
    print("Initializing models...")
    # Using 'small' for speed, can switch to 'base' or 'large' for higher quality
    da_model = DepthAnythingWrapper(model_id="LiheYoung/depth-anything-small-hf", device=device)
    midas_model = MidasWrapper(model_type="DPT_Hybrid", device=device)
    
    # Process images
    image_paths = glob.glob(os.path.join(data_dir, "*"))
    print(f"Found {len(image_paths)} images to process.")
    
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        print(f"Processing {filename}...")
        
        try:
            # Inference
            depth_da = da_model.infer(img_path)
            depth_midas = midas_model.infer(img_path)
            
            # Save comparison
            output_path = os.path.join(results_dir, f"compare_{filename}")
            save_comparison(img_path, depth_midas, depth_da, output_path)
            
        except Exception as e:
            print(f"Failed to process {filename}: {e}")

    print("Stress test complete! Check results/ folder.")

if __name__ == "__main__":
    main()
