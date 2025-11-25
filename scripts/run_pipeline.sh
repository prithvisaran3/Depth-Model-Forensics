#!/bin/bash
set -e

# Parse arguments
INPUT_IMG=""
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --input)
      INPUT_IMG="$2"
      shift 2
      ;;
    --out)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$INPUT_IMG" || -z "$OUTPUT_DIR" ]]; then
  echo "Usage: ./run_pipeline.sh --input <image_path> --out <output_dir>"
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Step 1: Depth Estimation..."
# We need to set PYTHONPATH so python can find src
export PYTHONPATH=$PYTHONPATH:.
python src/depth/infer.py "$INPUT_IMG" "$OUTPUT_DIR/depth"

echo "Step 2: Stereogram Generation..."
# We'll use a small python script inline or call a new script. 
# Let's create a dedicated script for the pipeline glue code to keep bash simple.
python scripts/pipeline_glue.py "$OUTPUT_DIR/depth.npy" "$OUTPUT_DIR/stereogram.png"

echo "Pipeline completed. Results in $OUTPUT_DIR"
