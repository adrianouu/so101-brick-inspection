# SO-101 Brick Inspection

**Perceive. Detect. Inspect.** An SO-101 robot arm picks Duplo bricks, holds each one up to an inspection camera,
checks it for defects and places it on a coloured plate.

Built for the Intel Physical AI Challenge at the European Robotics House Hackathon in Zurich, 4–6 December 2026.

<p align="center">
  <img src="assets/demo.gif" width="420" alt="The SO-101 picks a red brick, presents it to the inspection camera and places it on the orange plate">
  <br><sub>One full cycle on the real arm: pick, present, place (2× speed).</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/dima1992/pi05-so101-grip-works">Policy (π0.5)</a> ·
  <a href="https://huggingface.co/datasets/dima1992/so101_isaac_split50_pick">Simulated pick dataset</a> ·
  <a href="https://huggingface.co/datasets/dima1992/so101_isaac_split50_place">Simulated place dataset</a> ·
  <a href="https://huggingface.co/dima1992/so101-pick-rig">Rig code on Hugging Face</a>
</p>

## Results

| Metric | Result |
|---|---|
| Brick placed onto the plate | **10 / 10** |
| Defect check (Anomalib) | **8 / 10** |
| Average time per task | 19 s |
| Policy inference, PyTorch | 820 ms |
| Policy inference, PyTorch with `torch.compile` | 570 ms |
| Policy inference, OpenVINO | **430 ms** (1.9× faster than PyTorch) |
| Average power | 15 W |
| Energy per episode | 415 J |

Details and the system measurements are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

<p align="center"><img src="assets/pipeline.svg" width="900" alt="Pipeline: see, pick, present, inspect, place, with the chip each stage runs on"></p>

1. **See.** A fixed top camera sees the bricks and the three plates. A wrist camera adds a close view of the gripper.
2. **Pick.** The π0.5 policy receives both images, the joint state and an instruction such as
   `pick up the red cube for inspection`.
3. **Present.** The arm holds the brick in front of the inspection camera.
4. **Inspect.** RF-DETR cuts the brick out of the image. PatchCore scores the cut-out: a low score means OK, a high
   score means defect.
5. **Place.** A second instruction, such as `put cube to the orange plate`, names the target plate.

### Workcell

| | |
|---|---|
| <img src="assets/workcell.jpg" width="420" alt="The workcell from above"> | **Arm:** SO-101 follower with six Feetech STS3215 servos<br>**Top camera:** Intel RealSense D415, fixed above the table<br>**Inspection camera:** Intel RealSense D415 on a small stand<br>**Wrist camera:** Innomaker U20CAM<br>**Source area:** black tape square<br>**Targets:** orange, purple and green plate |

## Defect inspection

The inspection has two stages, so the background never reaches the defect detector.

| Stage | Model | Output |
|---|---|---|
| Segmentation | RF-DETR Instance Segmentation 2XL | Mask of the brick, everything else turned black |
| Anomaly detection | PatchCore (Anomalib) | Anomaly score and an OK / DEFECT verdict |

| | Defective brick | Clean brick |
|---|---|---|
| Inspection camera | <img src="assets/inspection_defect.jpg" width="330" alt="Orange brick with a drawn mark, flagged as defect with score 0.83"> | <img src="assets/inspection_ok.jpg" width="330" alt="Clean brick, accepted with score 0.23"> |
| Masked input for PatchCore | <img src="assets/masked_defect.png" width="200" alt="Masked defective brick"> | <img src="assets/masked_ok.png" width="200" alt="Masked clean brick"> |
| Score | 0.83 → **DEFECT** | 0.23 → **OK** |

PatchCore learns what a clean brick looks like and measures how far a new image deviates from that. It needs no
labelled examples of every possible defect.

## The policy

The arm is driven by [π0.5](https://huggingface.co/dima1992/pi05-so101-grip-works), a vision-language-action model
fine-tuned for this workcell with imitation learning. A VLA was chosen for three properties: recovery after a failed
attempt, generalisation and adaptability.

| | |
|---|---|
| Base model | `lerobot/pi05_base`, all 4.1 billion parameters fine-tuned |
| Training data | 230 real episodes, 69,555 frames at 30 fps (about 39 minutes) |
| Split | 207 training and 23 validation episodes |
| Inputs | Top camera, wrist camera, six joint values, one text instruction |
| Output | Chunks of 50 actions |
| Published checkpoint | Step 12,000, validation action error 0.668 (mean absolute error) |

The task is split into two skills with six instructions in total:

- `pick up the {red, green, yellow} cube for inspection`
- `put cube to the {orange, purple, green} plate`

More on data, training and inference: [docs/DATA_AND_POLICY.md](docs/DATA_AND_POLICY.md).

## How the training data is recorded

Besides teleoperation, the rig can demonstrate the task by itself. [`pick/pick_server.py`](pick/pick_server.py) is a
classical pick-and-place system that acts as the **expert policy** and records every cycle as training data:

1. RF-DETR segments the bricks in the top camera image.
2. The outline of a 3D box is fitted to each mask, which gives the position and rotation of the brick on the table.
3. Inverse kinematics finds a reachable grasp from above. Several jaw directions are tested in parallel.
4. The arm follows one smooth trajectory through all waypoints and stops only to grasp, present and release.
5. The target plate is chosen at random, so the data covers every plate.
6. The camera checks where the brick landed. The episode is labelled with that plate, and discarded if the brick
   missed the plates.

Missed grasps, dropped bricks and stalled cameras are discarded automatically, too. The same web app can also sort
bricks by colour without any learned policy.

## Simulation

The workcell was rebuilt in Isaac Sim with the same arm, plates, camera positions and tape square. The two simulated
datasets contain 50 pick and 50 place episodes.

<p align="center">
  <img src="assets/real_vs_sim.gif" width="760" alt="The same episode on the real table and in simulation, seen by the top camera">
  <br><sub>The same episode seen by the top camera. Left: real. Right: simulation (4× speed).</sub>
</p>

## Every chip has a job

| Chip | Runs | Reason |
|---|---|---|
| **GPU** | π0.5 policy and RF-DETR segmentation | Both need the GPU: the policy because of its size, RF-DETR because it is not supported on the NPU |
| **NPU** | PatchCore (Anomalib) | Runs efficiently on the NPU |
| **CPU** | Harness script | Connects cameras, models and arm |

## Repository

```
├── pick/               Pick-and-place app, data recording, policy input/output
├── calibration/        Camera calibration and camera-to-robot registration
├── so101/              Arm model: URDF, forward kinematics, joint mapping
├── dataset_tools/      Viewers for recorded datasets
├── docs/               Calibration, data and policy, benchmarks
└── assets/             Images for this page
```

| File | Purpose |
|---|---|
| [`pick/pick_server.py`](pick/pick_server.py) | Web app: manual picking, automatic sorting, data collection |
| [`pick/vision.py`](pick/vision.py) | Cameras, RF-DETR, brick pose, plate and source-area detection |
| [`pick/planner.py`](pick/planner.py) | Grasp and release planning |
| [`pick/traj.py`](pick/traj.py) | Smooth trajectories with speed and acceleration limits |
| [`pick/rig.py`](pick/rig.py) | Joint model, kinematics, servo communication |
| [`pick/recorder.py`](pick/recorder.py), [`pick/to_lerobot.py`](pick/to_lerobot.py) | Episode recording and conversion to LeRobot v3.0 |
| [`pick/inference_io.py`](pick/inference_io.py) | Observations and actions for running a trained policy |
| [`pick/trajlog.py`](pick/trajlog.py) | Log of every motion at 50 Hz |
| [`calibration/charuco_calib.py`](calibration/charuco_calib.py) | Camera calibration with a ChArUco board |
| [`calibration/touch_board.py`](calibration/touch_board.py) | Camera position relative to the robot base |
| [`dataset_tools/`](dataset_tools) | Browser and Rerun viewers for datasets |

**Not included:** the RF-DETR and PatchCore weights, the Anomalib inspection stage, the OpenVINO export and the harness
script. The policy weights are on [Hugging Face](https://huggingface.co/dima1992/pi05-so101-grip-works).

## Getting started

Requirements: Linux, Python 3.12, an SO-101 follower arm calibrated with LeRobot, the cameras listed above, and a
CUDA GPU for RF-DETR in the pick server.

```bash
git clone https://github.com/adrianouu/so101-brick-inspection.git
cd so101-brick-inspection
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. Calibrate.** The files in `calibration/top/` describe one specific workcell. A different setup needs its own
calibration first: [docs/CALIBRATION.md](docs/CALIBRATION.md).

**2. Start the pick server.**

```bash
export PICK_CHECKPOINT=/path/to/rfdetr_checkpoint.pth
python pick/pick_server.py --port /dev/ttyACM0 --top serial:TOP_SERIAL --wrist serial:WRIST_SERIAL
```

`TOP_SERIAL` and `WRIST_SERIAL` are the USB serial numbers of the two cameras. A `/dev/video*` path works as well.

**3. Open http://localhost:8090**, record the inspection pose and the rest pose, then start automatic sorting or data
collection.

> **Safety:** "STOP" holds the arm in place. "Torque off" makes the arm limp, so a lifted arm falls.

## Licence note

The SO-101 URDF in `so101/` is covered by the Apache-2.0 licence in
[`so101/LICENSE-SO-ARM100.txt`](so101/LICENSE-SO-ARM100.txt).

## Team

Teammembers: Filippo, Dzmitry, Shipra
