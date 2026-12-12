"""ChArUco calibration of a fixed context camera (RealSense D415 colour stream via V4L2).

Board: 10 x 7 squares, 25 mm squares, DICT_6X6 markers (~16.75 mm, measured from the image).

    python3 calibration/charuco_calib.py capture   --dev 8 --name top     # live window, auto-captures varied poses
    python3 calibration/charuco_calib.py calibrate --name top              # intrinsics + distortion -> top/intrinsics.json
    python3 calibration/charuco_calib.py extrinsic --dev 8 --name top      # board flat on the table -> top/extrinsic.json

capture keys: SPACE capture now, u undo last, c calibrate with what is captured, q quit.
Auto-capture fires when >= 15 corners are seen, the board is held still for ~0.5 s and the view differs
from all earlier captures (position in the image, distance, tilt).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

A = cv2.aruco
DICT = A.getPredefinedDictionary(A.DICT_6X6_250)
BOARD = A.CharucoBoard((10, 7), 0.025, 0.01675, DICT)
DETECTOR = A.CharucoDetector(BOARD)
W, H = 640, 480
ROOT = Path(__file__).resolve().parent


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(10):
        cap.read()
    return cap


def detect(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc, ci, mc, mi = DETECTOR.detectBoard(g)
    if ci is None or len(ci) < 4:
        return None, None
    return cc.reshape(-1, 2), ci.ravel()


def pose_feature(cc, ci):
    """Rough view descriptor: board centre (normalised), apparent size, tilt (from a nominal camera)."""
    obj = BOARD.getChessboardCorners()[ci]
    K = np.array([[550, 0, W / 2], [0, 550, H / 2], [0, 0, 1.]])
    ok, rvec, tvec = cv2.solvePnP(obj, cc, K, None)
    n = cv2.Rodrigues(rvec)[0][:, 2]                       # board normal in the camera frame
    c = cc.mean(0)
    return np.r_[c[0] / W, c[1] / H, 3 * np.ptp(cc, 0).max() / W, n[0] * 1.5, n[1] * 1.5]


def calibrate(name, show=True):
    d = ROOT / name
    obj_pts, img_pts, files = [], [], []
    for f in sorted(d.glob("cap_*.png")):
        cc, ci = detect(cv2.imread(str(f)))
        if cc is None or len(ci) < 8:
            continue
        o, i = BOARD.matchImagePoints(cc.reshape(-1, 1, 2), ci)
        obj_pts.append(o.astype(np.float32)); img_pts.append(i.astype(np.float32)); files.append(f.name)
    if len(files) < 8:
        print(f"only {len(files)} usable views, need >= 8"); return None
    flags = cv2.CALIB_FIX_K3
    def run(o, i):
        return cv2.calibrateCamera(o, i, (W, H), None, None, flags=flags)
    rms, K, dist, rvecs, tvecs = run(obj_pts, img_pts)
    def view_err(k):
        p, _ = cv2.projectPoints(obj_pts[k], rvecs[k], tvecs[k], K, dist)
        return float(np.sqrt(((p.reshape(-1, 2) - img_pts[k].reshape(-1, 2)) ** 2).sum(1).mean()))
    errs = [view_err(k) for k in range(len(files))]
    keep = [k for k, e in enumerate(errs) if e < max(3 * np.median(errs), .5)]
    if len(keep) < len(files):
        print("dropping outlier views:", [files[k] for k in range(len(files)) if k not in keep])
        obj_pts = [obj_pts[k] for k in keep]; img_pts = [img_pts[k] for k in keep]; files = [files[k] for k in keep]
        rms, K, dist, rvecs, tvecs = run(obj_pts, img_pts)
        errs = [view_err(k) for k in range(len(files))]
    # parameter uncertainty (std) from the extended calibration
    _, _, _, _, _, std_in, _, _ = cv2.calibrateCameraExtended(obj_pts, img_pts, (W, H), K.copy(), dist.copy(), flags=flags)
    std_in = std_in.ravel()
    corners = np.concatenate([i.reshape(-1, 2) for i in img_pts])
    cover = np.zeros((4, 4), int)
    for x, y in corners:
        cover[min(int(y / H * 4), 3), min(int(x / W * 4), 3)] += 1
    res = {"camera": name, "image_size": [W, H], "rms_px": round(float(rms), 3), "views": len(files),
           "K": K.round(3).tolist(), "dist_k1_k2_p1_p2_k3": dist.ravel().round(5).tolist(),
           "fx_fy_cx_cy_std": std_in[:4].round(2).tolist(), "per_view_error_px": dict(zip(files, np.round(errs, 3).tolist())),
           "coverage_4x4_corner_counts": cover.tolist(),
           "board": "ChArUco 10x7, 25 mm squares, 16.75 mm DICT_6X6 markers"}
    (d / "intrinsics.json").write_text(json.dumps(res, indent=1))
    if show:
        print(json.dumps({k: v for k, v in res.items() if k != "per_view_error_px"}, indent=1))
    return res


def capture(dev, name):
    d = ROOT / name
    d.mkdir(exist_ok=True)
    caps = sorted(d.glob("cap_*.png"))
    feats, pts = [], []
    for f in caps:
        cc, ci = detect(cv2.imread(str(f)))
        if cc is not None and len(ci) >= 6:
            feats.append(pose_feature(cc, ci)); pts.append(cc)
    cap = open_cam(dev)
    hist, msg, msg_t, last_res = [], "", 0, None
    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("calib", 1280, 960)
    while True:
        ok, img = cap.read()
        if not ok:
            continue
        view = img.copy()
        for p in pts:                                     # coverage so far
            for x, y in p:
                cv2.circle(view, (int(x), int(y)), 2, (0, 200, 255), -1)
        cc, ci = detect(img)
        status, color = "show the board", (0, 0, 255)
        manual = False
        key = cv2.waitKey(1) & 0xFF
        if cc is not None:
            A.drawDetectedCornersCharuco(view, cc.reshape(-1, 1, 2), ci.reshape(-1, 1), (0, 255, 0))
            hist.append((time.time(), dict(zip(ci.tolist(), cc))))
            hist = [h for h in hist if time.time() - h[0] < .5]
            common = set(hist[0][1]) & set(hist[-1][1])
            motion = np.mean([np.linalg.norm(hist[-1][1][i] - hist[0][1][i]) for i in common]) if common else 99
            f = pose_feature(cc, ci) if len(ci) >= 6 else None
            novel = f is not None and (not feats or min(np.linalg.norm(f - g) for g in feats) > .18)
            still = time.time() - hist[0][0] > .4 and motion < 1.0
            if len(ci) < 15:
                status = f"{len(ci)} corners - show more of the board"
            elif not novel:
                status, color = "pose already captured - move/tilt the board", (0, 165, 255)
            elif not still:
                status, color = "new pose - hold still...", (0, 255, 255)
            else:
                status, color = "capture", (0, 255, 0)
            if (status == "capture") or (key == 32 and len(ci) >= 8):
                n = len(list(d.glob("cap_*.png")))
                path = d / f"cap_{n:03d}.png"
                cv2.imwrite(str(path), img)
                feats.append(f if f is not None else np.zeros(5)); pts.append(cc)
                msg, msg_t, hist = f"captured {path.name}", time.time(), []
        if key == ord("u"):
            files = sorted(d.glob("cap_*.png"))
            if files:
                files[-1].unlink(); feats.pop(); pts.pop()
                msg, msg_t = f"removed {files[-1].name}", time.time()
        if key == ord("c"):
            last_res = calibrate(name, show=True)
            msg, msg_t = (f"RMS {last_res['rms_px']:.2f} px, f {last_res['K'][0][0]:.1f}/{last_res['K'][1][1]:.1f}"
                          if last_res else "need >= 8 views"), time.time()
        if key == ord("q"):
            break
        n = len(feats)
        hint = ("1) flat, fill the image  2) tilt ~30-45 deg left/right/up/down  3) corners of the image  "
                "4) closer + farther") if n < 25 else "enough views: press c to calibrate, q to quit"
        cv2.rectangle(view, (0, 0), (W, 46), (0, 0, 0), -1)
        cv2.putText(view, f"views {n}  |  {status}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
        cv2.putText(view, hint, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1, cv2.LINE_AA)
        if time.time() - msg_t < 2:
            cv2.putText(view, msg, (8, H - 12), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("calib", view)
    cap.release()
    cv2.destroyAllWindows()


def extrinsic(dev, name, frames=30):
    """Board lying flat on the table: camera pose in the board frame (origin = board corner 0, z up out of the board)."""
    intr = json.loads((ROOT / name / "intrinsics.json").read_text())
    K, dist = np.array(intr["K"], float), np.array(intr["dist_k1_k2_p1_p2_k3"], float)
    cap = open_cam(dev)
    print("waiting for the board lying still on the table ...", flush=True)
    seen = None
    while True:                                   # board visible for 3 s in a row before measuring
        ok, img = cap.read()
        cc, ci = detect(img) if ok else (None, None)
        if cc is None or len(ci) < 20:
            seen = None
            continue
        seen = seen or time.time()
        if time.time() - seen > 3:
            break
    rv, tv, errs = [], [], []
    while len(rv) < frames:
        ok, img = cap.read()
        cc, ci = detect(img) if ok else (None, None)
        if cc is None or len(ci) < 20:
            continue
        o, i = BOARD.matchImagePoints(cc.reshape(-1, 1, 2), ci)
        ok, r, t = cv2.solvePnP(o, i, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        p, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(((p - i) ** 2).sum(-1)).mean())); rv.append(r.ravel()); tv.append(t.ravel())
    cv2.imwrite(str(ROOT / name / "extrinsic_view.png"), img)
    cap.release()
    R = cv2.Rodrigues(np.median(rv, 0))[0]
    t = np.median(tv, 0)
    T_cam_board = np.eye(4); T_cam_board[:3, :3] = R; T_cam_board[:3, 3] = t
    T_board_cam = np.linalg.inv(T_cam_board)
    view_dir = T_board_cam[:3, 2]
    res = {"T_cam_board": T_cam_board.round(6).tolist(), "T_board_cam": T_board_cam.round(6).tolist(),
           "camera_height_above_board_m": round(abs(float(T_board_cam[2, 3])), 4),
           "camera_tilt_from_vertical_deg": round(float(np.degrees(np.arccos(abs(view_dir[2])))), 2),
           "distance_to_board_origin_m": round(float(np.linalg.norm(t)), 4),
           "reprojection_px": round(float(np.mean(errs)), 3), "jitter_t_mm": (np.std(tv, 0) * 1000).round(2).tolist(),
           "note": "board frame: origin at the first inner chessboard corner, x along the 10-square side, "
                   "z = board normal (OpenCV convention, pointing into the table for a board seen from above)"}
    (ROOT / name / "extrinsic.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("capture", "calibrate", "extrinsic"))
    ap.add_argument("--dev", type=int, default=8, help="/dev/videoN of the colour stream (top D415: 8, inspect D415: 14)")
    ap.add_argument("--name", default="top")
    a = ap.parse_args()
    if a.what == "capture":
        capture(a.dev, a.name)
    elif a.what == "calibrate":
        calibrate(a.name)
    else:
        extrinsic(a.dev, a.name)
