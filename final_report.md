# Depth to Stereogram Pipeline: Final Report

## 1. Introduction
This project implements a production-quality pipeline to generate autostereograms (Single Image Random Dot Stereograms - SIRDS) from monocular RGB images. The pipeline utilizes state-of-the-art depth estimation (MiDaS) and a robust stereogram generator based on constraint satisfaction.

## 2. Methodology

### 2.1 Depth Estimation
We employ MiDaS (DPT-Hybrid) to estimate relative depth from a single RGB image. MiDaS is chosen for its robustness across diverse scenes. The output is normalized to a 0-1 range, where 1 represents the closest point.

### 2.2 Disparity Mapping
Depth is mapped to disparity using a linear transformation:
$$ d = d_{min} + (d_{max} - d_{min}) \times depth_{norm} $$
where $d$ is the pixel shift. We typically use $d_{max} \approx 30-40$ pixels for a tile width of 100 pixels.

### 2.3 Stereogram Generation
The core generator uses a constraint satisfaction approach. For each scanline, we identify constraints:
$$ color(x) = color(x - (tile\_width - d(x))) $$
We use a Union-Find data structure (or equivalent array linking) to resolve these constraints efficiently, ensuring that linked pixels share the same color. This handles hidden surface removal implicitly by processing constraints in a specific order or by the nature of the linkage.

### 2.4 Reconstruction
To verify the generated stereograms, we implement a classical reconstruction method using `cv2.StereoSGBM`. We treat the single image as a stereo pair where the "left" and "right" views are the image itself, searching for disparities around the tile width.

## 3. Experiments & Ablation

We analyzed the effect of:
- **Tile Width**: Larger width reduces the repetition frequency but allows for more depth levels.
- **Max Disparity**: Higher disparity increases depth perception but can cause "ghosting" or difficulty in fusion.

(See `results/ablation_*.png` for visual results)

## 4. Results
The pipeline successfully generates perceivable 3D stereograms from synthetic and real images. Reconstruction metrics (RMSE) confirm that the encoded depth is recoverable.

## 5. Conclusion
We have delivered a fully reproducible, containerized pipeline for creating autostereograms. Future work could include learned inversion networks and real-time video generation.
