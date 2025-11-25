import numpy as np

def normalize_depth(depth_map, method="minmax", min_val=0.0, max_val=1.0):
    """
    Normalize depth map to a specific range.
    Args:
        depth_map: Input depth map (numpy array).
        method: "minmax" or "percentile" (robust to outliers).
        min_val: Target minimum value.
        max_val: Target maximum value.
    Returns:
        Normalized depth map.
    """
    if method == "minmax":
        d_min = depth_map.min()
        d_max = depth_map.max()
    elif method == "percentile":
        d_min = np.percentile(depth_map, 2)
        d_max = np.percentile(depth_map, 98)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
        
    if d_max - d_min < 1e-8:
        return np.zeros_like(depth_map) + min_val
        
    normalized = (depth_map - d_min) / (d_max - d_min)
    normalized = np.clip(normalized, 0, 1)
    return normalized * (max_val - min_val) + min_val

def depth_to_disparity(depth_map, max_disp=30, min_disp=0, method="inverse"):
    """
    Convert depth map to disparity map.
    Args:
        depth_map: Normalized depth map (usually 0 to 1, where 1 is close).
        max_disp: Maximum disparity (shift in pixels).
        min_disp: Minimum disparity.
        method: "inverse" (standard for stereograms) or "linear".
    Returns:
        Disparity map (pixels to shift).
    """
    # In autostereograms, "depth" usually means "elevation" from the background.
    # Higher value = closer = more disparity.
    
    if method == "linear":
        # Simple linear mapping: depth 0 -> min_disp, depth 1 -> max_disp
        return min_disp + depth_map * (max_disp - min_disp)
    elif method == "inverse":
        # Physically, disparity ~ 1/depth. 
        # If input 'depth_map' is actually inverse depth (like MiDaS output often is),
        # then we can map it linearly to disparity.
        # MiDaS output is proportional to inverse depth.
        # So if we have normalized MiDaS output (0..1), we can treat it as disparity directly.
        return min_disp + depth_map * (max_disp - min_disp)
    else:
        raise ValueError(f"Unknown method: {method}")

def auto_tune_parameters(depth_map, target_max_disp=30):
    """
    Propose parameters based on depth map statistics.
    For now, returns suggested max_disp.
    """
    # Simple heuristic: if depth map has high variance, we might want more disparity range
    # to distinguish layers. But usually max_disp is constrained by comfort (e.g. < 1/10th width).
    return {
        "max_disp": target_max_disp,
        "min_disp": 0
    }
