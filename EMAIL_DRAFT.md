# Email Draft: Project Proposal

**Subject**: Project Proposal: Stress-Testing Foundation Models (Depth Anything V2 vs. MiDaS)

**Dear Professor [Professor's Last Name],**

We hope this email finds you well.

We (Prithvi Saran Sathyasaran and Roshini Venkateswaran) would like to propose a final project focused on a rigorous **stress test and comparative analysis** of the recently released **"Depth Anything V2"** (CVPR 2024) foundation model.

**The Concept:**
While "Depth Anything V2" claims zero-shot generalization across any image domain, we hypothesize that it still suffers from fundamental physics-based limitations inherent to monocular vision. Instead of a standard implementation, we propose a **"Failure Mode Analysis"** where we pit this new SOTA model against the industry baseline (**MiDaS v3.1**) on a curated "Stress Dataset" of challenging edge cases.

**Our Methodology:**
We have designed a pipeline to test these models on:
1.  **Specular Reflections**: Does the model understand a mirror is a flat surface, or does it estimate the depth of the reflection?
2.  **Transparency**: Can it detect glass obstacles, or does it "see through" them?
3.  **Sim2Real**: How does it handle abstract sketches compared to photorealistic images?
4.  **Atmospheric Conditions**: Analyzing robustness to fog and low light.

**Preliminary Findings:**
We have already run initial experiments and found some surprising results. For instance, while Depth Anything V2 is generally smoother, **MiDaS actually outperforms it in preserving high-frequency details in line drawings**, which we validated using depth histogram analysis. We also demonstrated that both models catastrophically fail on mirror reflections, treating them as windows.

**Deliverable:**
We plan to document these findings in a detailed **technical blog post** (Medium style), supported by side-by-side visualizations and quantitative analysis, rather than just a code repository.

Does this "Stress Test" approach align with your expectations for the final project? We believe this critical analysis of a SOTA paper offers more academic value than a standard application demo.

Best regards,

**Prithvi Saran Sathyasaran & Roshini Venkateswaran**
[Course Name/Number]
