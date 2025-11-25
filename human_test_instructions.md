# Human Perception Test Instructions

## Goal
To evaluate the quality of the generated autostereograms.

## Instructions for Participants
1. **Setup**: View the images on a standard monitor, roughly 50-60cm away.
2. **Method**: Use the "wall-eyed" (divergent) viewing method. Look *through* the screen as if looking at a distant object.
3. **Task**: For each image, indicate:
    - **Perceived?**: Yes/No (Did you see a 3D shape?)
    - **Clarity**: 1-5 (1 = Vague blob, 5 = Sharp edges)
    - **Shape**: Describe what you see (e.g., "Sphere", "Cube").

## Recording Results
Please record your answers in the `results.csv` file.

## Example `results.csv`
```csv
Participant_ID,Image_ID,Perceived,Clarity,Shape_Description
1,synthetic_stereogram.png,Yes,4,Sphere
2,synthetic_stereogram.png,No,1,N/A
```
