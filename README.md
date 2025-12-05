# Stress Testing Depth Anything V2
## A Comparative Analysis of Monocular Depth Estimation Foundation Models

**Authors**: Prithvi Saran Sathyasaran & Roshini Venkateswaran
**Course**: Computer Vision (Master's)

---

### 1. Abstract
This project conducts a rigorous stress test of **Depth Anything V2** (CVPR 2024), evaluating its robustness against the industry-standard **MiDaS v3.1**. While foundation models excel at standard scenes, we investigate their failure modes in challenging, out-of-distribution domains: specular reflections, transparency, adverse weather, and non-photorealistic imagery.

### 2. Motivation
"Zero-shot" generalization is a bold claim. To verify it, we must test the models on data they were *not* explicitly designed for.
*   *Can the model distinguish a mirror reflection from a window?*
*   *Does it hallucinate depth in 2D sketches?*
*   *How does signal-to-noise ratio in low light affect geometric consistency?*

### 3. Methodology
We employ a comparative inference pipeline:
1.  **Input**: A curated "Stress Dataset" (Mirrors, Glass, Night, Art).
2.  **Models**: 
    *   **Candidate**: Depth Anything V2 (Small/Base)
    *   **Baseline**: MiDaS (DPT-Hybrid)
3.  **Analysis**: Qualitative side-by-side comparison of depth maps, focusing on edge preservation and semantic understanding.

### 4. Usage
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download stress test data
python scripts/download_data.py

# 3. Run the comparative analysis
python scripts/run_stress_test.py
```

### 5. Results
Results are generated in the `results/` directory as side-by-side comparisons. See `REPORT.md` for the detailed analysis.
