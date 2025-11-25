import pytest
import numpy as np
from src.stereo_generator.generator import StereogramGenerator

def test_generator_initialization():
    gen = StereogramGenerator()
    assert gen is not None

def test_generate_stereogram_shape():
    gen = StereogramGenerator()
    depth = np.zeros((100, 100), dtype=np.float32)
    stereogram = gen.generate_stereogram(depth, tile_width=20)
    
    assert stereogram.shape == (100, 100, 3)
    assert stereogram.dtype == np.uint8

def test_generate_stereogram_pattern():
    gen = StereogramGenerator()
    depth = np.zeros((50, 50), dtype=np.float32)
    pattern = np.random.randint(0, 255, (20, 20, 3), dtype=np.uint8)
    
    stereogram = gen.generate_stereogram(depth, pattern=pattern, tile_width=20)
    assert stereogram.shape == (50, 50, 3)

def test_generate_pair_shape():
    gen = StereogramGenerator()
    depth = np.zeros((100, 100), dtype=np.float32)
    left, right = gen.generate_pair(depth)
    
    assert left.shape == (100, 100, 3)
    assert right.shape == (100, 100, 3)
