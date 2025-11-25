import pytest
import numpy as np
from src.reconstruction.reconstruct import DepthReconstructor
from src.reconstruction.metrics import compute_rmse, compute_abs_rel

def test_metrics():
    pred = np.array([10, 20, 30], dtype=np.float32)
    gt = np.array([10, 20, 30], dtype=np.float32)
    assert compute_rmse(pred, gt) == 0.0
    assert compute_abs_rel(pred, gt) == 0.0
    
    pred = np.array([11, 20, 30], dtype=np.float32)
    # RMSE: sqrt((1^2)/3) = 0.577
    assert np.isclose(compute_rmse(pred, gt), 0.57735, atol=1e-4)

def test_reconstruction_initialization():
    recon = DepthReconstructor()
    assert recon is not None

def test_reconstruction_shape():
    # Create a dummy stereogram (random noise)
    stereogram = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    recon = DepthReconstructor(method="SGBM")
    disp = recon.reconstruct(stereogram, tile_width=20, max_disp_search=16)
    
    assert disp.shape == (100, 100)
    assert disp.dtype == np.float32
