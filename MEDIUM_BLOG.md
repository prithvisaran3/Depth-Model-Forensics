# Breaking "Depth Anything": A Forensic Analysis of Computer Vision’s Newest Foundation Model

**By Prithvi Saran Sathyasaran & Roshini Venkateswaran**
*Master's Candidates, Computer Vision*

---

### The Promise of "Zero-Shot"
In the fast-moving world of Computer Vision, 2024 was the year of **"Depth Anything V2"**.

Released by Lihe Yang et al., this foundation model promised what researchers have chased for decades: **robust, zero-shot metric depth estimation** on *any* image. Trained on a staggering **62 million images**, it claimed to have "solved" the geometry of the world, generalizing effortlessly from indoor scenes to outdoor landscapes without fine-tuning.

The hype was undeniable. But as graduate students, we are trained to be skeptics. We know that deep learning models are excellent pattern matchers, but are they *physicists*? Do they understand light, matter, and space, or have they just memorized the statistical layout of the internet?

For our final project, we decided to find out. We didn't want to run a standard benchmark. We wanted to conduct a **forensic stress test**. We pitted the new heavyweight champion (**Depth Anything V2**) against the industry-standard veteran (**MiDaS v3.1**) on a curated dataset of **6 distinct edge cases** designed to break them: mirrors, transparency, abstract sketches, adversarial attacks, and optical illusions.

Here is the story of how we broke the SOTA.

---

### Part I: The Physics Failures

#### 1. The Mirror Paradox
Mirrors are the ultimate test for a depth model. They violate the **Lambertian assumption**—the principle that a point on a surface looks the same from any angle. To a human, a mirror is a flat object on a wall. To a camera (and a naive model), it is a window into another world.

**The Test:** A simple photo of a mirror reflecting a room.
**The Question:** Will the model detect the flat surface of the glass, or will it be fooled by the reflection?

![Mirror Comparison](results_blog_v2/mirror_test_compare.png)
*Caption: Left: Original Image. Center: MiDaS. Right: Depth Anything V2.*

**The Verdict:**
MiDaS performed surprisingly well here. It correctly identified the mirror and managed to capture about 80% of the structure inside the reflection, though it still struggled with some depth consistency. In contrast, **Depth Anything V2** failed to capture the details within the mirror, missing the internal geometry almost entirely and treating the reflection as a vague, undefined region.

#### 2. The Transparency Trap (Glass)
Glass is invisible to depth sensors unless they understand context (refraction, specular highlights).

![Glass Comparison](results_blog_v2/glass_test_compare.png)
*Caption: A glass vase. To a robot, this should be an obstacle. To the model, it's a ghost.*

**The Verdict:**
**MiDaS** was the clear winner. It successfully identified the glass bowl and even differentiated the water depth from the glass surface, showing a subtle but accurate separation. **Depth Anything V2**, on the other hand, failed to distinguish the object. It blurred the glass into the background, showing only faint artifacts of the water and missing the clear boundary of the vessel.

---

### Part II: The "Newer is Better" Fallacy

We assumed the newer model would win every category. We were wrong.

#### 3. The Sketch Test (Sim2Real)
We fed the models a line drawing—a domain far removed from their photorealistic training data.

![Sketch Comparison](results_blog_v2/sketch_test_compare.png)
*Caption: A highly detailed sketch of a cathedral. Notice the intricate architectural lines.*

**The Verdict:**
Here, the tables turned. While MiDaS captured the rough outline, it struggled to resolve the precise geometry of the foreground building, leaving the structure somewhat ambiguous. **Depth Anything V2** demonstrated superior generalization. It reconstructed the cathedral's structure with remarkable clarity and detail, proving that its massive training set allows it to handle abstract, non-photorealistic domains with precision.

![Histogram](results_blog_v2/sketch_test_hist.png)
*Caption: The histogram comparison shows the depth distribution differences between the two models.*

---

### Part III: The Adversarial Interrogation

Finally, we stopped playing nice. We wanted to know if the model was truly "seeing" the scene or just relying on biased heuristics. We generated an **Adversarial Dataset** by inverting colors, rotating images, and injecting noise.

#### 4. The "Color Prior" Test (Inversion)
We took a foggy forest scene and inverted the colors. The bright fog became dark, and the natural colors were flipped to their complements.

![Inverted Fog](results_v2/inverted/atmospheric/foggy_forest_compare.png)

**The Insight:**
If the model relies heavily on specific color cues (e.g., "white/grey = fog/far"), this inversion should break it. Surprisingly, Depth Anything V2 held up reasonably well! This suggests it has learned to rely on **structural cues** (perspective, texture gradients) rather than just simple color correlations. This is a point in its favor.

#### 5. The Orientation Bias (Rotation)
We took a photorealistic city street and rotated it 180 degrees. The sky is now the floor.

![Rotated Street](results_blog_v2/street_rotated_compare.png)

**The Insight:**
The results were nuanced. Both models managed to reconstruct the inverted building structures surprisingly well, defying our expectation of a total collapse. However, **Depth Anything V2** showed superior object detection, perfectly capturing the cars on the "ceiling" (road), whereas **MiDaS** missed them entirely.

Despite this, both models struggled with the distant buildings, failing to resolve their structure accurately. This suggests that while local object recognition (cars) is robust to rotation, the global understanding of perspective (vanishing points for distant objects) is brittle when the scene is inverted.

---

### Part IV: The Limits of Trickery

We weren't satisfied yet. We wanted to find the absolute breaking point. We threw one more "impossible" scenario at the models.

#### 6. The Bubble Test (Transparency & Refraction)
A large soap bubble floating in a room.
*   **Hypothesis:** A bubble is a physical object with a surface. A robot needs to know it's there.
*   **Result:** **MiDaS** captured the spherical structure of the bubble clearly. **Depth Anything V2** failed significantly; it merged the left side of the bubble with the background and completely hallucinated the table structure inside the reflection. While both struggled with the complex refraction inside the bubble, MiDaS correctly identified the *presence* of the object, whereas DA V2 treated it largely as air.

![Bubble](results_blog_v2/soap_bubble_test_compare.png)
*Caption: A soap bubble. MiDaS (Center) detects the film surface. Depth Anything V2 (Right) looks through it, hallucinating the background.*

---

### Conclusion: The Trade-Off Between Semantics and Physics

So, is **Depth Anything V2** the undisputed king of depth estimation?
The answer is no. Our forensic analysis reveals a fascinating trade-off between **Semantic Understanding** and **Physical Precision**.

**The Summary of Battle:**
*   **Physics (Mirrors, Glass, Bubbles):** **MiDaS Wins.** It correctly identified glass bowls, mirror reflections, and soap bubbles where Depth Anything V2 failed.
*   **Semantics (Sketches, Fog):** **Depth Anything V2 Wins.** It demonstrated superior generalization, de-hazing forests and reconstructing cathedral sketches with clarity.
*   **Orientation (Rotation):** **Mixed.** Depth Anything V2 is better at detecting local objects (cars) even when upside down, but both models fail to grasp global perspective when the world is inverted.

**Why is this happening?**
We hypothesize that Depth Anything V2's massive scale training has made it an **"Idealist."** It tries to see the world as it *should* be—clean, smooth, and geometrically consistent. This makes it excellent at hallucinating structure in sketches or through fog. However, this same trait makes it blind to "anomalies" like glass, mirrors, or bubbles; it looks past the surface to find the "room" behind it because that fits its learned model of the world.

**MiDaS**, being an older model, behaves more like a **"Realist."** It is more sensitive to raw texture and edge cues. It sees the glint on the glass, the frame of the mirror, or the film of the bubble and interprets it as an object, rather than smoothing it away.

**How do we improve?**
To build the next generation of Foundation Models, we suggest:
1.  **Physics-Aware Training Data:** We need datasets that explicitly label "transparent" and "reflective" surfaces. Current datasets often treat these as valid depth (the reflection), reinforcing the error.
2.  **Hybrid Loss Functions:** We need loss functions that penalize "over-smoothing." We should combine the semantic consistency of Depth Anything with the texture-sensitivity of MiDaS.
3.  **Semantic Gating:** Future models should have an auxiliary head that detects material properties (Glass, Mirror, Water) and switches prediction modes accordingly—estimating the surface depth for obstacles, but perhaps the refractive depth for other tasks.

As we move toward deploying these models in self-driving cars and robotics, **Scale is not enough.** We need models that don't just recognize a car on a ceiling, but understand *why* it shouldn't be there.

*This project was conducted as part of the Master's in Computer Vision curriculum.*
