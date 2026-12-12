"""SO-101 follower on the real rig: joint model from the touch registration, FK / IK in the robot base frame,
Feetech STS3215 bus with writes.

Joint model (calibration/top/base_extrinsic.json, with_joint_offsets):
    q = urdf_mid + reading / 100 * servo_tick_half_range + mapping_v2_offset + touch_fitted_offset
Readings are LeRobot's normalised units (arm RANGE_M100_100, gripper RANGE_0_100) from the calibration stored
in the servos.
"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CALIB = ROOT / "calibration"                    # camera and base calibration (top/*.json)
WORK = ROOT / "so101"                           # arm.py, so101.urdf, episode_setup.json
sys.path.insert(0, str(HERE / ".deps"))
sys.path.insert(0, str(WORK))
import scservo_sdk as scs                          # noqa: E402
from arm import CHAIN, JOINTS, point, transforms   # noqa: E402

NAMES = list(CHAIN)
SETUP = json.loads((WORK / "episode_setup.json").read_text())
LIM = np.array([[float(JOINTS[n].find("limit").get(s)) for n in CHAIN] for s in ("lower", "upper")])
MID = (LIM[1] + LIM[0]) / 2
OFF = np.deg2rad(SETUP["joint_mapping"]["offsets_deg"])
REG = json.loads((CALIB / "top/base_extrinsic.json").read_text())["with_joint_offsets"]
EXTRA = np.deg2rad(REG["joint_offsets_deg_added_to_mapping_v2"])
T_BASE_CAM = np.array(REG["T_base_cam_opencv"])
K = np.array(json.loads((CALIB / "top/intrinsics.json").read_text())["K"], float)
Z_TABLE = 0.0                                   # table plane in the base frame (sim: -2.4 mm, board top +4.9 mm)

# points in gripper_link (m)
TIP = np.array([-.0099, -.0002, -.1044])        # fixed-jaw tip
FIXED_FACE_X = -.0079                           # inner face of the fixed jaw along gripper_link x (jaws close along x)
GP = np.array([.0096, .0026, -.0955])           # object centre between the jaws in the sim replay
READING_LIMIT = 97.0


def gripper_T(q5):
    return transforms(np.r_[np.asarray(q5)[:5], 0], np.eye(4))["gripper_link"]


def link_points(q5):
    """Base-frame points used for table-clearance checks: wrist, gripper origin, fixed-jaw tip."""
    T = transforms(np.r_[np.asarray(q5)[:5], 0], np.eye(4))
    return np.array([T["wrist_link"][:3, 3], T["gripper_link"][:3, 3], point(T["gripper_link"], TIP)])


class JointModel:
    def __init__(self, cal):
        self.cal = cal
        self.lo = np.array([cal[n]["min"] for n in NAMES], float)
        self.hi = np.array([cal[n]["max"] for n in NAMES], float)
        self.half = (self.hi - self.lo) / 2 * 2 * np.pi / 4096

    def readings(self, ticks):
        r = (np.asarray(ticks, float) - self.lo) / (self.hi - self.lo)
        return np.r_[r[:5] * 200 - 100, r[5] * 100]

    def ticks(self, readings):
        r = np.asarray(readings, float)
        u = np.r_[(np.clip(r[:5], -READING_LIMIT, READING_LIMIT) + 100) / 200, np.clip(r[5], 0, 100) / 100]
        return np.rint(self.lo + u * (self.hi - self.lo)).astype(int)

    def q(self, readings):
        return (MID + np.asarray(readings, float) / 100 * self.half + OFF + EXTRA)[:5]

    def r(self, q5):
        return (np.asarray(q5, float)[:5] - MID[:5] - OFF[:5] - EXTRA[:5]) / self.half[:5] * 100

    def q_bounds(self):
        a, b = self.q(np.full(6, -READING_LIMIT)), self.q(np.full(6, READING_LIMIT))
        return np.minimum(a, b), np.maximum(a, b)

    def tip(self, readings):
        return point(gripper_T(self.q(readings)), TIP)


def topdown(jaw_angle):
    """Gripper orientation: tool pointing down (gripper_link z up), jaws closing along (cos a, sin a, 0)."""
    x = np.array([np.cos(jaw_angle), np.sin(jaw_angle), 0])
    z = np.array([0, 0, 1.])
    return np.column_stack([x, np.cross(z, x), z])


def ik(model, p_target, R_target, guess5, pt=GP, w_rot=.05, w_reg=3.0, seeds=()):
    """5 joints putting gripper-link point pt at p_target (exact) with orientation R_target (least squares)."""
    lo, hi = model.q_bounds()
    best = None
    for g in [np.asarray(guess5, float)] + [np.asarray(s, float) for s in seeds]:
        def res(q):
            G = gripper_T(q)
            rot = Rotation.from_matrix(R_target.T @ G[:3, :3]).as_rotvec()
            return np.r_[(point(G, pt) - p_target) / .0005, rot / w_rot, (q - guess5) / w_reg]
        sol = least_squares(res, np.clip(g, lo + 1e-4, hi - 1e-4), bounds=(lo, hi), x_scale="jac")
        if best is None or sol.cost < best.cost:
            best = sol
    G = gripper_T(best.x)
    pos_err = float(np.linalg.norm(point(G, pt) - p_target))
    rot_err = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_target.T @ G[:3, :3]).as_rotvec())))
    return best.x, pos_err, rot_err


def project(p_base):
    """Base-frame points (N, 3) -> pixels (N, 2) of the top camera (640x480) and depth."""
    P = np.atleast_2d(p_base)
    Tcb = np.linalg.inv(T_BASE_CAM)
    X = P @ Tcb[:3, :3].T + Tcb[:3, 3]
    uv = X @ K.T
    return uv[:, :2] / uv[:, 2:], X[:, 2]


def arm_footprint(model, readings_list, width=.075, shape=(480, 640)):
    """Boolean image mask (top camera) covering the arm, gripper and a held brick at each of the given readings."""
    import cv2
    mask = np.zeros(shape, np.uint8)
    for r in readings_list:
        T = transforms(np.r_[model.q(r), 0], np.eye(4))
        pts = [T[k][:3, 3] for k in ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link")]
        pts += [point(T["gripper_link"], TIP), point(T["gripper_link"], GP)]
        uv, z = project(np.array(pts))
        for a, b, za, zb in zip(uv[:-1], uv[1:], z[:-1], z[1:]):
            th = int(np.clip(K[0, 0] * width / max(min(za, zb), .05), 2, 250))
            cv2.line(mask, tuple(int(x) for x in np.round(a)), tuple(int(x) for x in np.round(b)), 255, th)
    return mask > 0


def backproject(uv, z):
    """Pixels (N, 2) -> base-frame points on the plane z = const."""
    uv = np.atleast_2d(np.asarray(uv, float))
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ T_BASE_CAM[:3, :3].T
    c = T_BASE_CAM[:3, 3]
    s = (z - c[2]) / rays[:, 2]
    return c + rays * s[:, None]


class Bus:
    ADDR = {"min": (9, 2), "max": (11, 2), "homing": (31, 2), "torque": (40, 1), "goal": (42, 2), "torque_limit": (48, 2),
            "pos": (56, 2), "load": (60, 2), "volt": (62, 1), "temp": (63, 1), "moving": (66, 1)}

    def __init__(self, port, baud=1_000_000):
        self.ph = scs.PortHandler(port)
        self.pk = scs.PacketHandler(0)
        if not (self.ph.openPort() and self.ph.setBaudRate(baud)):
            raise IOError(f"cannot open {port}")
        self.lock = threading.RLock()
        self.sync = scs.GroupSyncWrite(self.ph, self.pk, 42, 2)
        self.sread = scs.GroupSyncRead(self.ph, self.pk, 56, 6)          # position, speed, load in one packet
        for i in range(1, 7):
            self.sread.addParam(i)

    def read(self, sid, reg):
        addr, n = self.ADDR[reg]
        with self.lock:
            f = self.pk.read1ByteTxRx if n == 1 else self.pk.read2ByteTxRx
            v, res, err = f(self.ph, sid, addr)
        if res != scs.COMM_SUCCESS:
            raise IOError(f"id {sid} {reg}: {self.pk.getTxRxResult(res)}")
        if reg == "homing" and v & (1 << 11):
            v = -(v & 0x7FF)
        if reg == "load" and v & (1 << 10):
            v = -(v & 0x3FF)
        return v

    def write(self, sid, reg, value):
        addr, n = self.ADDR[reg]
        with self.lock:
            f = self.pk.write1ByteTxRx if n == 1 else self.pk.write2ByteTxRx
            res, err = f(self.ph, sid, addr, int(value))
        if res != scs.COMM_SUCCESS:
            raise IOError(f"id {sid} write {reg}: {self.pk.getTxRxResult(res)}")

    def calib(self):
        return {n: {k: self.read(i, k) for k in ("min", "max", "homing")} for i, n in enumerate(NAMES, 1)}

    def positions(self):
        return np.array([self.read(i, "pos") for i in range(1, 7)])

    def state(self):
        """(position ticks, speed ticks/s, load 0.1 %) of all six servos with one sync read (~1.3 ms)."""
        with self.lock:
            res = self.sread.txRxPacket()
            if res != scs.COMM_SUCCESS:
                raise IOError(f"sync read: {self.pk.getTxRxResult(res)}")
            pos, spd, load = [], [], []
            for i in range(1, 7):
                p, v, l = (self.sread.getData(i, 56, 2), self.sread.getData(i, 58, 2), self.sread.getData(i, 60, 2))
                pos.append(p)
                spd.append(-(v & 0x7FFF) if v & 0x8000 else v)
                load.append(-(l & 0x3FF) if l & 0x400 else l)
        return np.array(pos), np.array(spd), np.array(load)

    def torque_on(self):
        with self.lock:
            pos = self.positions()
            for i in range(1, 7):
                self.write(i, "goal", pos[i - 1])
            for i in range(1, 7):
                self.write(i, "torque", 1)

    def torque_off(self):
        with self.lock:
            for i in range(1, 7):
                try:
                    self.write(i, "torque", 0)
                except IOError:
                    pass

    def torque_state(self):
        return [self.read(i, "torque") for i in range(1, 7)]

    def goals(self, ticks):
        with self.lock:
            self.sync.clearParam()
            for i, v in enumerate(ticks, 1):
                v = int(v)
                self.sync.addParam(i, [v & 0xFF, (v >> 8) & 0xFF])
            res = self.sync.txPacket()
        if res != scs.COMM_SUCCESS:
            raise IOError(f"sync write: {self.pk.getTxRxResult(res)}")

    def close(self):
        self.ph.closePort()
