import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np

class DepthAnythingWrapper:
    def __init__(self, model_id="LiheYoung/depth-anything-small-hf", device="cpu"):
        self.device = device
        print(f"Loading Depth Anything ({model_id}) on {device}...")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def infer(self, image_path):
        image = Image.open(image_path).convert("RGB")
        
        # Prepare input
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth

        # Interpolate to original size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        )

        # Convert to numpy
        depth = prediction.squeeze().cpu().numpy()
        return depth
