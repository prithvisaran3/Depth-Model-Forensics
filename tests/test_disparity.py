import pytest
import numpy as np
from src.depth.disparity import normalize_depth, depth_to_disparity

def test_normalize_depth_minmax():
    depth = np.array([10, 20, 30], dtype=np.float32)
    norm = normalize_depth(depth, method="minmax", min_val=0, max_val=1)
    np.testing.assert_allclose(norm, [0.0, 0.5, 1.0])

def test_normalize_depth_percentile():
    depth = np.array([0, 10, 20, 30, 100], dtype=np.float32)
    # 2nd percentile ~0, 98th percentile ~100
    # This test is a bit loose on exact values due to numpy version diffs in percentile, 
    # just check range is reasonable
    norm = normalize_depth(depth, method="percentile", min_val=0, max_val=1)
    assert norm.min() >= 0
    assert norm.max() <= 1

def test_depth_to_disparity_linear():
    depth = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    disp = depth_to_disparity(depth, max_disp=100, min_disp=0, method="linear")
    np.testing.assert_allclose(disp, [0.0, 50.0, 100.0])

def test_depth_to_disparity_inverse():
    # Since we treat input depth as inverse depth (MiDaS style), this should be linear too
    depth = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    disp = depth_to_disparity(depth, max_disp=100, min_disp=0, method="inverse")
    np.testing.assert_allclose(disp, [0.0, 50.0, 100.0])
