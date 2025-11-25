import torch
import cv2
import numpy as np
import urllib.request
import os

class DepthEstimator:
    def __init__(self, model_type="DPT_Hybrid", device=None):
        """
        Initialize MiDaS depth estimator.
        Args:
            model_type: "DPT_Large" or "DPT_Hybrid" or "MiDaS_small"
            device: "cuda", "mps", or "cpu". If None, auto-detect.
        """
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Loading MiDaS model: {model_type} on {self.device}...")
        
        # Load model from torch.hub
        # We use strict=False because sometimes there are minor mismatches in hub versions
        self.midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.midas.to(self.device)
        self.midas.eval()
        
        # Load transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

    def infer(self, img_path_or_array):
        """
        Estimate depth from an image.
        Args:
            img_path_or_array: Path to image or numpy array (RGB).
        Returns:
            depth_map: Numpy array of depth values (float32), original resolution.
        """
        if isinstance(img_path_or_array, str):
            img = cv2.imread(img_path_or_array)
            if img is None:
                raise ValueError(f"Could not load image: {img_path_or_array}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = img_path_or_array

        input_batch = self.transform(img).to(self.device)

        with torch.no_grad():
            prediction = self.midas(input_batch)

            # Resize to original resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()
        return depth_map

    def save_depth(self, depth_map, output_path_base):
        """
        Save depth map as .npy and colorized .png
        """
        # Save raw
        np.save(f"{output_path_base}.npy", depth_map)
        
        # Normalize for visualization
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        depth_norm = (depth_map - depth_min) / (depth_max - depth_min + 1e-8)
        depth_vis = (depth_norm * 255).astype(np.uint8)
        
        # Colorize (Plasma is good for depth)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)
        cv2.imwrite(f"{output_path_base}.png", depth_color)
        
        return f"{output_path_base}.png"

if __name__ == "__main__":
    # Simple CLI for testing
    import sys
    if len(sys.argv) > 2:
        estimator = DepthEstimator()
        depth = estimator.infer(sys.argv[1])
        estimator.save_depth(depth, sys.argv[2])
        print(f"Depth saved to {sys.argv[2]}.npy and .png")
