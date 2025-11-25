# Magic Eye for the AI Age: Generating Autostereograms with Python and Deep Learning

Remember those "Magic Eye" books from the 90s? You stare at a noisy pattern, cross your eyes just right, and suddenly a 3D shape pops out. Today, we're building a pipeline to generate these **autostereograms** automatically from any photo using Deep Learning.

## The Pipeline
1. **Depth Estimation**: We use **MiDaS**, a transformer-based model, to guess the 3D structure of a 2D image.
2. **Disparity Mapping**: We convert depth to "disparity"—the shift required to fool your brain.
3. **Pattern Generation**: We use a constraint-solving algorithm to warp a pattern according to the disparity.

## How it Works
Our eyes perceive depth through binocular disparity. An autostereogram encodes this disparity into a repeating pattern. If a point is close to you, the pattern repeats more frequently (shorter period). If it's far, it repeats less frequently.

We implemented a **Union-Find** based generator that links pixels together. If pixel A and pixel B need to be the same color for your left and right eyes to fuse them, we "union" them. Finally, we assign random colors to each set of linked pixels.

## Results
We tested on synthetic spheres and real scenes. The results are trippy and effective!

[Insert Image Here]

## Try it Yourself
Check out the code on GitHub. You can run the whole thing in Docker with one command.

Happy gazing!
