# Data and policy

## Sources of demonstrations

| Source | Description |
|---|---|
| Teleoperation | A person guides the arm and the motion is recorded |
| Expert policy | `pick/pick_server.py` performs the task by itself and records it |
| Simulation | The same workcell in Isaac Sim, [50 pick](https://huggingface.co/datasets/dima1992/so101_isaac_split50_pick) and [50 place](https://huggingface.co/datasets/dima1992/so101_isaac_split50_place) episodes |

The published π0.5 checkpoint was trained on 230 real episodes. The simulated datasets are not part of its training
configuration.

## Episodes

Each cycle is recorded as two episodes:

| Episode | Starts | Ends | Instruction |
|---|---|---|---|
| Pick | First motion from the rest pose | After the pause at the inspection pose | `pick up the <colour> cube for inspection` |
| Place | First motion toward the plate | After 2 s back at rest | `put cube to the <plate> plate` |

## Dataset format

Datasets are stored in the LeRobot v3.0 format at 30 fps.

| Key | Format |
|---|---|
| `observation.state` | Six measured joint values |
| `action` | Six commanded joint values, about 80–160 ms ahead of the measured ones |
| `observation.images.top camera` | 640 × 480 RGB |
| `observation.images.wrist cam` | 640 × 480 RGB |
| `task` | The instruction |

The joint order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Arm joints range from −100
to 100, the gripper from 0 to 100.

Episodes are first stored in `pick/recordings/`. A background process then converts them to a dataset in
`pick/datasets/`. It needs its own environment:

```bash
python3.12 -m venv pick/.venv-lerobot
pick/.venv-lerobot/bin/pip install "lerobot[dataset]==0.6.1" opencv-python
```

## Viewing a dataset

```bash
pip install pandas pyarrow rerun-sdk
python dataset_tools/inspect_dataset.py pick/datasets/NAME
python dataset_tools/review_dataset_rerun.py pick/datasets/NAME
```

The first viewer runs in the browser, the second one in Rerun.

## Training

| Setting | Value |
|---|---|
| Base model | `lerobot/pi05_base` |
| Trained parameters | All 4.1 billion |
| Hardware | NVIDIA B200 GPUs |
| Batch size | 80 |
| Learning rate | 2.5e-5 with cosine decay, 1,000 warm-up steps |
| Action chunk | 50 actions |
| Arm actions | Relative to the joint state at the start of the chunk |
| Gripper actions | Absolute |
| Image augmentation | Crop and small rotation. Colours stay unchanged because the instructions name them |
| Published checkpoint | Step 12,000 of a planned 50,000 |

Weights, full configuration and normalisation statistics:
[dima1992/pi05-so101-grip-works](https://huggingface.co/dima1992/pi05-so101-grip-works).

## Running a policy on the arm

`pick/inference_io.py` provides camera images and joint values with the same preprocessing as the recording, and sends
actions to the servos. Run it from the `pick/` folder:

```python
from inference_io import RigIO

io = RigIO()
obs = io.observation("pick up the red cube for inspection")
action = policy(obs)          # any policy that returns six joint values
io.send_action(action)        # repeat at 30 Hz
```

**Units:** `RigIO` uses the normalised joint values described above, while the model card of the π0.5 checkpoint lists
joints in degrees. The units have to be checked and, if necessary, converted before the two are connected.
