# Depth to Stereogram Pipeline

A production-quality pipeline to generate autostereograms (Magic Eye images) from RGB images using monocular depth estimation.

## Features
- **Depth Estimation**: Uses MiDaS (DPT) for robust depth prediction.
- **Stereogram Generation**: Efficient, customizable random-dot stereogram generator.
- **Reconstruction**: Classical and optional learned methods to recover depth from stereograms.
- **Evaluation**: Comprehensive metrics (RMSE, SSIM) and human perception test harness.

## Quick Start
```bash
# Run with Docker
docker build -t depth-stereo .
docker run -v $(pwd):/app depth-stereo ./scripts/run_pipeline.sh --input examples/sample.png --out results/
```

## Structure
- `src/depth/`: Depth estimation logic.
- `src/stereo_generator/`: Autostereogram generation.
- `src/reconstruction/`: Depth recovery from stereograms.
- `notebooks/`: Analysis and ablation studies.
- `tests/`: Unit and integration tests.
