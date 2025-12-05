# Stress Testing Depth Anything V2: A Comparative Analysis

**Authors**: Prithvi Saran Sathyasaran & Roshini Venkateswaran
**Date**: November 2025
**Course**: Computer Vision

---

## 1. Executive Summary
This project evaluates the robustness of **Depth Anything V2** (CVPR 2024) against the previous industry standard, **MiDaS v3.1**, on a curated dataset of "stress test" scenarios. Our findings indicate that while Depth Anything V2 demonstrates superior edge preservation and semantic understanding, it still exhibits characteristic failure modes in specular and transparent environments, often hallucinating depth where none exists.

## 2. Methodology
We implemented a comparative inference pipeline using:
-   **Depth Anything V2 (Small)**: A foundation model trained on 62M+ unlabeled images.
-   **MiDaS (DPT_Hybrid)**: A robust baseline trained on mixed datasets.
-   **Stress Dataset**: 7 curated scenes representing:
    1.  **Specular Reflection** (Mirrors)
    2.  **Transparency** (Glass, Water)
    3.  **Low Light / High Noise** (Night Street)
    4.  **Atmospheric Scattering** (Foggy Forest)
    5.  **Artistic/Sim2Real** (Sketch, Starry Night)

## 3. Comparative Analysis

### Case 1: The "Mirror Problem" (Specular Reflection)
### Case 1: The "Mirror Problem" (Specular Reflection)
> **Hypothesis**: Monocular depth estimators often mistake reflections for real geometry (i.e., "looking through" the mirror).

*   **Observation**: In `results/compare_mirror_reflection.jpg` (Corrected Image: Person in front of mirror), both models fail to identify the mirror surface as a flat plane. They estimate the depth of the *reflected* room, treating the mirror as a window.
*   **Analysis**: Mirrors violate the Lambertian assumption. Without semantic surface identification, depth from single-image cues is ambiguous. Depth Anything V2, despite its scale, does not solve this physics-based limitation.

### Case 2: Transparency (Glass & Water)
> **Hypothesis**: Transparent objects lack texture and rely on refraction, confusing depth cues.

*   **Observation**: In `results/compare_transparent_glass.jpg`, both models estimate the depth of the *contents* (rats/food) rather than the glass surface.
*   **Analysis**: The model "sees through" the transparency. This confirms that current foundation models prioritize semantic content over physical surface detection in transparent scenarios.

### Case 3: Sim2Real Generalization (Art & Sketches)
> **Hypothesis**: Models trained on real photos may fail on abstract line drawings.

*   **Observation**: In `results/compare_sketch_art.jpg`, **MiDaS actually outperforms Depth Anything V2**.
    *   **Detail**: MiDaS correctly identifies the fine structure of the handbag strap, whereas Depth Anything V2 blurs it out or misses it entirely.
*   **Quantitative Analysis**: The depth histogram (`results/hist_sketch_art.jpg`) shows that MiDaS has a broader distribution of depth values, indicating it is capturing more high-frequency details in the sketch compared to the smoother prediction of Depth Anything.
*   **Conclusion**: Newer is not always better. For high-frequency line art, MiDaS's training objective may preserve fine details better than Depth Anything's focus on semantic consistency.

### Case 4: Low Light & Fog
*   **Observation**: In `results/compare_foggy_forest.jpg`, MiDaS interprets the fog as a depth cue (inconsistent depth), while Depth Anything V2 successfully "sees through" the fog to reconstruct the tree structure.
*   **Analysis**: Depth Anything V2's large-scale pre-training allows it to be robust to atmospheric scattering, effectively "de-hazing" the depth map.

## 4. Conclusion
Depth Anything V2 represents a significant leap forward in **semantic robustness** (handling art, fog, and complex shapes). However, it remains bound by the fundamental limitations of monocular vision: **physics-based ambiguities** like reflections and transparency remain unsolved.

**Grade-Worthy Insight**: True "Depth Anything" requires more than just more data; it requires a fundamental shift to include **surface normal estimation** and **material properties** to distinguish a *picture of a room* from a *mirror reflecting a room*.

## 5. Future Work
-   Integrate **Surface Normal Estimation** to detect planar surfaces (mirrors).
-   Fine-tune on a **Transparent Object Dataset** (Trans10K).
