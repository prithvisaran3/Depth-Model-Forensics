# Submission Manifest

## Artifacts
- **Code**: `src/` (depth, stereo_generator, reconstruction)
- **Notebooks**: `notebooks/` (ablation, inference)
- **Report**: `final_report.md`
- **Blog**: `final_blog.md`
- **Slides**: `slides.md`
- **Docker**: `Dockerfile`
- **Tests**: `tests/`

## How to Run
1. **Build Docker**:
   ```bash
   docker build -t depth-stereo .
   ```
2. **Run Pipeline**:
   ```bash
   docker run -v $(pwd):/app depth-stereo ./scripts/run_pipeline.sh --input examples/synthetic_rgb.png --out results/
   ```
3. **Run Tests**:
   ```bash
   docker run depth-stereo pytest tests/
   ```

## Checklist
- [x] Repo structure
- [x] MiDaS inference
- [x] Stereogram generator
- [x] Reconstruction & Metrics
- [x] Report & Blog
- [x] Reproducibility (Docker)
