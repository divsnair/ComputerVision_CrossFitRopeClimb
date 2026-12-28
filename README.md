# Motion Stitched using CV

One script, `motion_stitched.py`, that turns the 12 photos of a rope climb into one picture: every step of the climb on its own rope in the same gym, plus a 3× print version and a coaching version with the skeleton and knee/hip angles.

| Step | What happens |
|---|---|
| 1 Line the photos up | Small camera movements are corrected so all 12 photos match exactly. |
| 2 Make an empty room | The climber is removed to get a clean background of the gym. |
| 3 Cut out the climber | AI models (Mask R-CNN, and DeepLabV3 for steps 11–12) trace the body's outline. |
| 4 Place each climber | Each cut-out goes on its own rope, side by side, at its real height and size. |
| 5 Fix the ropes | Each rope is joined and evened out so it looks like one continuous real rope. |
| 6 Blend the edges | The edges are softened so each climber sits naturally in the room. |
| 7 Zoom the feet | The feet at steps 4–10 are enlarged in place so the foot lock is easy to see. |
| 8 Make a large version | The picture is enlarged 3× and sharpened for printing. |
| 9 Add the skeleton | An AI model (Keypoint R-CNN) finds the joints; knee and hip angles are measured. |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run downloads the three AI models from torchvision (about 600 MB, cached afterwards).

## Run

```bash
.venv/bin/python motion_stitched.py
```

- Photos are read from `/Users/divyanair/Downloads/CoachPhilRopeClimb/RopeClimbStepsSorted`. Use another folder with `IMAGE_DIR=/path .venv/bin/python motion_stitched.py`. Files are matched by their leading step number (`1_StandNextToRope.HEIC`, `2_...`); HEIC is supported.
- Results go to `output/`:
  - `step2_empty_room.jpg`: the empty gym
  - `step6_blended.jpg`: all climbers, before the feet zoom
  - `step7_final.jpg`: the final picture
  - `step8_final_3x.jpg`: the 3× print version
  - `step9_skeleton.jpg`: the coaching version with joints and angles
  - `rope_climb_feet_zoom_4_5.jpg`: the composite with zoom boxes on the feet at steps 5 and 6, taken from the original photos
  - `feet_closeups_step5_step6.jpg`: those two foot close-ups side by side

`Rope_Climb_Steps_Explained.pdf` walks through every step with pictures.

Settings (rope positions, lifts, size, framing, feet-zoom spots) are at the top of the script.
