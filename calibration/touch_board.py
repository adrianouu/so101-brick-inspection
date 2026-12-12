"""Camera -> robot base: touch ChArUco board corners with the follower's fixed-jaw tip.

    uv run --python 3.12 --with feetech-servo-sdk --with numpy --with scipy --with opencv-python \
        python calibration/touch_board.py --port /dev/ttyACM0

Read-only on the bus (torque is never changed). Follower readings come from the LeRobot calibration stored
in the servos (same units as test_dataset); joint angles via the fitted mapping v2 (episode_setup.json),
forward kinematics via so101.urdf. A touch is recorded when SPACE is pressed (window focused). Order: A..H (top/touch_targets.png).
After 4 touches: rigid fit board -> base, residuals, camera pose in the robot base frame -> top/base_extrinsic.json.
Window keys: SPACE record touch, u undo last touch, q quit.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "so101"
sys.path.insert(0, str(WORK))
from arm import CHAIN, JOINTS, point, transforms  # noqa: E402
import so101_bus as sb                             # noqa: E402

SETUP = json.loads((WORK / "episode_setup.json").read_text())
LIM = np.array([[float(JOINTS[n].find("limit").get(s)) for n in CHAIN] for s in ("lower", "upper")])
HALF, MID = (LIM[1] - LIM[0]) / 2, (LIM[1] + LIM[0]) / 2
OFF = np.deg2rad(SETUP["joint_mapping"]["offsets_deg"])
SCALE = np.array(SETUP["joint_mapping"]["scales"])
TIP = np.array([-.0099, -.0002, -.1044])           # fixed-jaw tip in gripper_link (wrist_roll_follower STL)
LABELS = "ABCDEFGH"
IDS = [0, 8, 53, 45, 4, 26, 49, 27]                 # inner chessboard corners (id = row * 9 + col)
BOARD_PTS = np.array([[(i % 9 + 1) * .025, (i // 9 + 1) * .025, 0] for i in IDS])
LIFT_REST = -88.0                                  # readings below this = arm parked on its stop, never a touch
CAL_FILE = HERE / "top/follower_servo_calibration.json"
FREE = [1, 2, 3]                                   # offsets fitted: lift, elbow, wrist flex (pan = board yaw, roll ~ on axis)


def set_cal(cal):
    """Joint half range from the servo calibration ticks (4096 ticks / turn); mapping v2's fitted scales were 8-25 %
    off for the current follower calibration (touch fit 8.4 mm rms, board tilted 13 deg vs 3.6 mm, 1.3 deg)."""
    global TICK_HALF
    TICK_HALF = np.array([(cal[n]["max"] - cal[n]["min"]) / 2 * 2 * np.pi / 4096 for n in sb.NAMES])


set_cal(json.loads(CAL_FILE.read_text()))


def tip_base(readings, extra=np.zeros(6)):
    q = MID + np.array(readings) / 100 * TICK_HALF + OFF + extra
    return point(transforms(np.r_[q[:5], 0], np.eye(4))["gripper_link"], TIP)


def kabsch(P, Q):
    """R, t minimising |R P + t - Q|."""
    cp, cq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def fit(touches, offsets):
    """Rigid board->base transform (+ joint offsets FREE if offsets)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    P = BOARD_PTS[[LABELS.index(t["label"]) for t in touches]]
    Rd = np.array([t["readings"] for t in touches])
    Q0 = np.array([tip_base(r) for r in Rd])
    R, t = kabsch(P, Q0)
    x0 = np.r_[Rotation.from_matrix(R).as_rotvec(), t, np.zeros(len(FREE) if offsets else 0)]
    def res(x):
        Rm = Rotation.from_rotvec(x[:3]).as_matrix()
        extra = np.zeros(6); extra[FREE if offsets else []] = x[6:]
        Q = np.array([tip_base(r, extra) for r in Rd])
        e = (P @ Rm.T + x[3:6] - Q).ravel() * 1000                     # mm
        return np.r_[e, x[6:] / np.radians(20)] if offsets else e        # weak prior: offsets ~ 0 +- 20 deg
    sol = least_squares(res, x0)
    Rm = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    extra = np.zeros(6); extra[FREE if offsets else []] = sol.x[6:]
    Q = np.array([tip_base(r, extra) for r in Rd])
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = sol.x[3:6]
    return T, np.linalg.norm(P @ Rm.T + sol.x[3:6] - Q, axis=1), np.degrees(extra)


def solve(touches):
    T_board_cam = np.array(json.loads((HERE / "top/extrinsic.json").read_text())["T_board_cam"])
    out = {"joint_model": "q = urdf_mid + reading/100 * servo_tick_half_range + mapping_v2_offset + joint_offsets",
           "touches": touches, "sim_episode_setup_camera_position_base_m": [round(v, 4) for v in SETUP["top_camera"]["position"]]}
    for name, use in (("rigid_only", False), ("with_joint_offsets", len(touches) >= 6)):
        if name == "with_joint_offsets" and not use:
            continue
        T, res, extra = fit(touches, use)
        T_base_cam = T @ T_board_cam
        out[name] = {"residual_mm": (res * 1000).round(1).tolist(), "rms_mm": round(float(np.sqrt((res ** 2).mean()) * 1000), 2),
                     "joint_offsets_deg_added_to_mapping_v2": extra.round(2).tolist(),
                     "T_base_board": T.round(6).tolist(), "T_base_cam_opencv": T_base_cam.round(6).tolist(),
                     "camera_position_base_m": T_base_cam[:3, 3].round(4).tolist(), "board_normal_in_base": T[:3, 2].round(4).tolist(),
                     "board_tilt_vs_base_deg": round(float(np.degrees(np.arccos(abs(T[2, 2])))), 2),
                     "board_surface_z_base_mm": round(float(T[2, 3] * 1000), 1)}
    best = out.get("with_joint_offsets", out["rigid_only"])
    out["residual_mm"], out["camera_position_base_m"] = best["residual_mm"], best["camera_position_base_m"]
    (HERE / "top/base_extrinsic.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--dev", type=int, default=8)
    args = ap.parse_args()
    bus = None
    while bus is None:
        try:
            bus = sb.Bus(args.port); cal = bus.calib()
        except Exception as e:
            print("waiting for the follower bus:", e, flush=True); bus = None; time.sleep(2)
    print("follower calibration:", json.dumps(cal), flush=True)
    set_cal(cal)
    cam = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ext = json.loads((HERE / "top/extrinsic.json").read_text())
    intr = json.loads((HERE / "top/intrinsics.json").read_text())
    Tcb = np.array(ext["T_cam_board"])
    uv = (np.array(intr["K"]) @ (BOARD_PTS @ Tcb[:3, :3].T + Tcb[:3, 3]).T).T
    uv = uv[:, :2] / uv[:, 2:] * 1.5                                # 640x480 -> 960x720 view
    hist, touches, msg, result = deque(), [], "", None
    rest = tip_base(sb.readings(bus.positions(), cal))            # start pose: never a touch
    W, H, PANEL = 960, 720, 230
    cv2.namedWindow("touch", cv2.WINDOW_NORMAL); cv2.resizeWindow("touch", W, H + PANEL)
    while True:
        r = sb.readings(bus.positions(), cal)
        p = tip_base(r)
        now = time.time()
        hist.append((now, p))
        while hist and now - hist[0][0] > 1.5:
            hist.popleft()
        span = max(np.linalg.norm(h[1] - p) for h in hist)
        still = span < .001 and now - hist[0][0] > 1.4
        low = r[1] > LIFT_REST and p[2] < .10
        ok, img = cam.read()
        view = np.zeros((H + PANEL, W, 3), np.uint8)
        if ok:
            view[:H] = cv2.resize(img, (W, H))
        for k, (u, v) in enumerate(uv.astype(int)):                # targets: green done, yellow next, red later
            done, nxt_k = k < len(touches), k == len(touches)
            col = (0, 220, 0) if done else (0, 255, 255) if nxt_k else (0, 0, 255)
            cv2.circle(view, (u, v), 14 if nxt_k else 7, col, 3 if nxt_k else 2)
            cv2.putText(view, LABELS[k], (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3 if nxt_k else .9, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(view, LABELS[k], (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3 if nxt_k else .9, col, 2, cv2.LINE_AA)
        nxt = LABELS[len(touches)] if len(touches) < len(LABELS) else "- (done, press q)"
        lines = [f"next: fixed-jaw tip on corner {nxt} (yellow), then SPACE   u undo, q quit",
                 f"tip (base) x {p[0]*1000:6.1f}  y {p[1]*1000:6.1f}  z {p[2]*1000:6.1f} mm  "
                 f"{'STILL' if still else 'moving'}{'' if low else '  (parked / too high)'}",
                 "touched: " + ", ".join(t["label"] for t in touches), msg]
        if result:
            lines.append(f"residuals mm {result['residual_mm']}")
            lines.append(f"camera in base {result['camera_position_base_m']}  (sim {result['sim_episode_setup_camera_position_base_m']})")
        for k, s in enumerate(lines):
            cv2.putText(view, s, (10, H + 30 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("touch", view)
        key = cv2.waitKey(30) & 0xFF
        if key == 32 and len(touches) < len(LABELS):                 # SPACE: record the current tip
            if not low:
                msg = "not recorded: arm is parked on its stop"
            else:
                touches.append({"label": LABELS[len(touches)], "readings": [round(x, 2) for x in r],
                                "tip_base": p.round(5).tolist(), "still": bool(still), "motion_mm": round(span * 1000, 2)})
                print("touch", touches[-1], flush=True)
                msg = f"recorded {touches[-1]['label']}" + ("" if still else "  (arm was moving! press u to redo)")
                if len(touches) >= 3:
                    result = solve(touches)
                    print("fit:", json.dumps({k: result[k] for k in ("residual_mm", "camera_position_base_m")}), flush=True)
        if key == ord("u") and touches:
            msg = f"removed {touches.pop()['label']}"; result = solve(touches) if len(touches) >= 3 else None
        if key == ord("q"):
            break
    bus.close(); cam.release(); cv2.destroyAllWindows()
    if result:
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
