import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_rmse(pred, gt):
    """Compute Root Mean Squared Error."""
    mask = (gt > 0) # Only evaluate where we have valid ground truth
    if not np.any(mask):
        return 0.0
    diff = pred[mask] - gt[mask]
    return np.sqrt(np.mean(diff**2))

def compute_abs_rel(pred, gt):
    """Compute Absolute Relative Error."""
    mask = (gt > 0)
    if not np.any(mask):
        return 0.0
    diff = np.abs(pred[mask] - gt[mask]) / gt[mask]
    return np.mean(diff)

def compute_ssim(img1, img2):
    """Compute Structural Similarity Index."""
    # Ensure images are same size and type
    if img1.shape != img2.shape:
        raise ValueError("Images must have same dimensions for SSIM")
        
    # If RGB, convert to Gray or use channel_axis
    if len(img1.shape) == 3:
        return ssim(img1, img2, channel_axis=2, data_range=255)
    else:
        return ssim(img1, img2, data_range=255)
