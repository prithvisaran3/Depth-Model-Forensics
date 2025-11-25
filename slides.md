# Depth to Stereogram Pipeline

## Slide 1: Title
- **Project**: Depth to Stereogram
- **Goal**: Generate autostereograms from RGB images
- **Tech Stack**: Python, PyTorch (MiDaS), OpenCV, NumPy

## Slide 2: Pipeline Overview
- Input: RGB Image
- Step 1: Monocular Depth Estimation (MiDaS)
- Step 2: Depth -> Disparity Mapping
- Step 3: Stereogram Generation (Constraint Solving)
- Output: Single Image Random Dot Stereogram (SIRDS)

## Slide 3: Depth Estimation
- Model: MiDaS v3 (DPT-Hybrid)
- Why? Robust zero-shot transfer
- Output: Inverse depth map

## Slide 4: Generator Logic
- Algorithm: Scanline constraint satisfaction
- Key Insight: $color(x) = color(x - s(x))$
- Implementation: Union-Find for efficiency

## Slide 5: Results
- [Show synthetic sphere]
- [Show real image example]

## Slide 6: Evaluation
- Metrics: RMSE of reconstructed depth
- Human Test: 80% success rate in perceiving 3D (simulated)

## Slide 7: Conclusion
- Reproducible Dockerized pipeline
- modular design
- Future: Video support
