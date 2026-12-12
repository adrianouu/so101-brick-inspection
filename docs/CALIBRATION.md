# Calibration

The pick server turns pixels into robot coordinates. That requires three things: the camera lens parameters, the
camera position, and an accurate joint model of the arm.

Run all commands from the repository root. `--dev` is the number of the camera's `/dev/video*` device.

## 1. Camera lens

```bash
python calibration/charuco_calib.py capture --dev 8 --name top
python calibration/charuco_calib.py calibrate --name top
```

The first command opens a live window and captures a ChArUco board (10 × 7 squares of 25 mm) from different angles. The
second one computes the lens parameters and writes `calibration/top/intrinsics.json`.

The included file uses the factory values of the RealSense D415. They match 50 views of the board to 0.43 pixels. The
separate fit to the board is kept in `intrinsics_board_fit.json`.

## 2. Board position

```bash
python calibration/charuco_calib.py extrinsic --dev 8 --name top
```

The board lies flat on the table. The result is the camera position relative to the board
(`calibration/top/extrinsic.json`).

## 3. Robot base

```bash
python calibration/touch_board.py --port /dev/ttyACM0 --dev 8
```

The arm is guided by hand, so the motor torque has to be off. The script only reads the servos. The tip of the fixed jaw touches up to eight marked board corners,
and the space bar records each touch. The script then calculates where the camera sits relative to the robot base. From
six touches on, it also corrects three joint angles: shoulder lift, elbow and wrist flex.

| | Average error (RMS) |
|---|---|
| Earlier joint model | 8.3 mm |
| Final joint model with corrected joints | **3.6 mm** |

The final result is `calibration/top/base_extrinsic.json`. Earlier attempts are kept in `calibration/top/archive/`.

## 4. Servo limits

`calibration/top/follower_servo_calibration.json` holds the servo limits of the arm used here. The pick server compares
them with the connected arm at start-up and waits if they differ. This prevents it from moving the wrong arm, so the
file has to be replaced when another arm is used.

## Files

| File in `calibration/top/` | Content |
|---|---|
| `intrinsics.json` | Lens parameters in use |
| `intrinsics_board_fit.json` | Lens parameters fitted to the board, for comparison |
| `extrinsic.json` | Camera position relative to the board |
| `base_extrinsic.json` | Camera position relative to the robot base, joint corrections |
| `follower_servo_calibration.json` | Servo limits of the follower arm |
