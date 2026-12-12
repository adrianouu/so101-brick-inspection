"""Context camera + RF-DETR segmentation + Duplo brick pose (x, y, yaw on the table) in the robot base frame."""
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

import rig

CHECKPOINT = os.environ.get("PICK_CHECKPOINT", str(Path.home() / "lego-rfdetr-2xl/results/checkpoint_best_total.pth"))
STUD = .0317                                   # Duplo pitch (2x2 brick outer size)
H_SIL = .022                                   # silhouette height: 19.2 mm body + part of the studs


COLOR_FOURCC = {"YUYV", "MJPG", "RGB3", "BGR3"}         # D415 IR nodes report UYVY


def _fourcc(cap):
    return int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")


def resolve_camera(spec):
    """'serial:<usb serial>' -> the colour video node of that USB camera (survives re-plugging / renumbering);
    an index or /dev path is returned as is. None if the camera is not present."""
    spec = str(spec)
    if not spec.startswith("serial:"):
        return int(spec) if spec.isdigit() else spec
    serial = spec.split(":", 1)[1]
    nodes = []
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda d: int(d.name[5:])):
        try:
            usb = (d / "device").resolve().parent
            if (usb / "serial").read_text().strip() == serial and (d / "index").read_text().strip() == "0":
                nodes.append(f"/dev/{d.name}")
        except OSError:
            continue
    for n in nodes:                                    # RealSense: depth / IR / colour nodes share the serial
        cap = cv2.VideoCapture(n, cv2.CAP_V4L2)
        ok = cap.isOpened() and _fourcc(cap) in COLOR_FOURCC
        cap.release()
        if ok:
            return n
    return None


class Camera:
    """Latest frame of a V4L2 camera, reopened (and re-resolved) automatically after a disconnect.
    dev: index, /dev path or 'serial:<usb serial>'."""

    def __init__(self, dev=8):
        self.spec = str(dev)
        self.dev = None
        self.frame, self.stamp, self.lock = None, 0.0, threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        self.dev = resolve_camera(self.spec)
        if self.dev is None:
            return None
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        cap, fails = None, 0
        while True:
            if cap is None:
                cap = self._open()
                if cap is None:
                    time.sleep(2)
                    continue
            ok, f = cap.read()
            if ok and f.shape[:2] == (480, 640):
                fails = 0
                with self.lock:
                    self.frame, self.stamp = f, time.time()
            else:
                fails += 1
                time.sleep(.05)
                if fails > 40:
                    cap.release()
                    cap, fails = None, 0

    def latest(self):
        with self.lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.stamp)


class Detector:
    def __init__(self, threshold=.5):
        import torch
        from rfdetr import RFDETRSeg2XLarge
        self.model = RFDETRSeg2XLarge.from_checkpoint(CHECKPOINT, device="cuda")
        self.model.inference(compile=False, dtype=torch.float16)
        self.threshold = threshold

    def __call__(self, bgr):
        det = self.model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=self.threshold, include_source_image=False)
        out = []
        for i in range(len(det)):
            mask = np.asarray(det.mask[i], bool)
            if mask.sum() < 80:
                continue
            out.append({"mask": mask, "conf": float(det.confidence[i])})
        return out


def box_corners(x, y, yaw, L, W, H=H_SIL, z0=None):
    z0 = rig.Z_TABLE if z0 is None else z0
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for dz in (0, H):
        for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            pts.append([x + c * a * L / 2 - s * b * W / 2, y + s * a * L / 2 + c * b * W / 2, z0 + dz])
    return np.array(pts)


def fit_brick(mask, S=3):
    """Pose of a box brick whose projected silhouette best overlaps the mask (IoU)."""
    ys, xs = np.nonzero(mask)
    x0, y0 = max(xs.min() - 12, 0), max(ys.min() - 12, 0)
    x1, y1 = min(xs.max() + 13, mask.shape[1]), min(ys.max() + 13, mask.shape[0])
    m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST).astype(bool)
    top = rig.backproject(np.c_[xs, ys] + .5, rig.Z_TABLE + H_SIL)[:, :2]
    (cx, cy), (w, h), ang = cv2.minAreaRect((top * 1000).astype(np.float32))
    L, W = (2 * STUD, STUD) if max(w, h) > 1.5 * min(w, h) else (STUD, STUD)
    yaw0 = np.radians(ang) + (0 if w >= h else np.pi / 2)

    def render(p):
        uv, _ = rig.project(box_corners(p[0], p[1], p[2], L, W))
        hull = cv2.convexHull(((uv - (x0, y0)) * S).astype(np.int32))
        r = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(r, hull, 1)
        return r.astype(bool)

    def cost(p):
        r = render(p)
        return 1 - (r & m).sum() / max((r | m).sum(), 1)

    best = None
    for dyaw in (0, np.radians(30), np.radians(-30)):
        p0 = np.array([cx / 1000, cy / 1000, yaw0 + dyaw])
        sol = minimize(cost, p0, method="Nelder-Mead",
                       options={"initial_simplex": [p0, p0 + (.004, 0, 0), p0 + (0, .004, 0), p0 + (0, 0, .25)],
                                "xatol": 2e-4, "fatol": 1e-4, "maxiter": 200})
        if best is None or sol.fun < best.fun:
            best = sol
    x, y, yaw = best.x
    period = np.pi / 2 if L == W else np.pi
    yaw = (yaw + period / 2) % period - period / 2
    return {"x": float(x), "y": float(y), "yaw": float(yaw), "L": L, "W": W, "iou": float(1 - best.fun)}


# ---------------------------------------------------------------- colours, plates, source area
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "white", "other"]
PLATE_HSV = {   # (hue ranges, S range, V min); OpenCV hue 0..180, measured on the rig 2026-12-05
    "orange": ([(0, 15), (172, 180)], (170, 256), 120),
    "purple": ([(115, 165)], (30, 120), 110),
    "green": ([(55, 90)], (100, 256), 60),
}
PLATE_RIM_Z = .02


def brick_color(bgr, mask):
    m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 20:
        m = mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[m].astype(float)
    s, v = np.median(hsv[:, 1]), np.median(hsv[:, 2])
    ang = hsv[:, 0] / 180 * 2 * np.pi
    h = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    if s < 60:
        return "white" if v > 140 else "other"
    for name, lo, hi in (("red", 0, 9), ("orange", 9, 17), ("yellow", 17, 35), ("green", 35, 90),
                         ("blue", 90, 130), ("purple", 130, 168), ("red", 168, 181)):
        if lo <= h < hi:
            return name
    return "other"


def detect_plates(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    out = {}
    for name, (hues, (s0, s1), v0) in PLATE_HSV.items():
        m = np.zeros(H.shape, bool)
        for a, b in hues:
            m |= (H >= a) & (H < b)
        m &= (S >= s0) & (S < s1) & (V >= v0)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [c for c in cs if cv2.contourArea(c) > 4000 and len(c) >= 5]
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        ell = cv2.fitEllipse(c)
        ctr = rig.backproject([ell[0]], PLATE_RIM_Z)[0]
        rim = rig.backproject(cv2.convexHull(c)[:, 0], PLATE_RIM_Z)
        r = float(np.median(np.linalg.norm(rim[:, :2] - ctr[:2], axis=1)))
        out[name] = {"xy": ctr[:2].tolist(), "r": r, "ellipse": [list(ell[0]), list(ell[1]), ell[2]]}
    return out


def detect_source(bgr):
    """Outer edge of the black tape square (bricks inside or on the tape do not disturb it) -> base-frame
    polygon on the table, or None. The tape frame = a dark blob with a light hole, roughly square."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 80) & (hsv[..., 1] < 120)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for i, c in enumerate(cs):
        if hier[0][i][3] >= 0:                    # outer contours only
            continue
        holes, j = 0.0, hier[0][i][2]
        while j >= 0:
            holes = max(holes, cv2.contourArea(cs[j]))
            j = hier[0][j][0]
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if holes < 2000 or not 6000 < area < 60000:
            continue
        ap = cv2.approxPolyDP(hull, .04 * cv2.arcLength(hull, True), True)
        if len(ap) != 4:
            continue
        sides = np.linalg.norm(ap[:, 0] - np.roll(ap[:, 0], 1, 0), axis=1)
        if sides.max() > 1.6 * sides.min():
            continue
        if best is None or area > cv2.contourArea(best):
            best = ap
    if best is None:
        return None
    return rig.backproject(best[:, 0].astype(float), rig.Z_TABLE)[:, :2].tolist()


def inside(poly, xy, margin=.005):
    """Point inside a base-frame polygon (grown by margin)."""
    c = cv2.pointPolygonTest(np.array(poly, np.float32) * 1000, (float(xy[0] * 1000), float(xy[1] * 1000)), True)
    return c >= -margin * 1000
