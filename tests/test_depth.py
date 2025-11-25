import pytest
import numpy as np
import os
from src.depth.infer import DepthEstimator

@pytest.fixture(scope="module")
def depth_estimator():
    # Use small model for testing to save time/memory
    return DepthEstimator(model_type="MiDaS_small", device="cpu")

def test_depth_estimator_initialization(depth_estimator):
    assert depth_estimator is not None
    assert depth_estimator.device.type == "cpu"

def test_inference_output_shape(depth_estimator):
    # Create a dummy image
    img = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    depth = depth_estimator.infer(img)
    
    assert depth is not None
    assert depth.shape == (240, 320)
    assert depth.dtype == np.float32

def test_save_depth(depth_estimator, tmp_path):
    depth = np.random.rand(100, 100).astype(np.float32)
    output_base = os.path.join(tmp_path, "test_depth")
    
    depth_estimator.save_depth(depth, output_base)
    
    assert os.path.exists(f"{output_base}.npy")
    assert os.path.exists(f"{output_base}.png")
    
    loaded_depth = np.load(f"{output_base}.npy")
    np.testing.assert_array_equal(depth, loaded_depth)
