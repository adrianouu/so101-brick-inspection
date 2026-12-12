"""Pick Duplo bricks seen by the context camera, present them at a hand-taught inspection pose, sort them onto plates.

    python pick/pick_server.py [--port /dev/ttyACM0] [--http 8090]
    open http://localhost:8090

Setup: free the arm, put it by hand at the inspection pose -> "Record inspection pose"; park it -> "Record rest pose".
Routing (saved in config.json until changed): brick colour -> orange / purple / green plate, put back, or skip.
Manual: click a brick -> Plan -> Pick & present -> Place (routed plate) / Put back.
Auto: repeats pick -> present -> place while the taped source area holds routable bricks.
Data collection: like auto, but the plate is random and every cycle is recorded as two LeRobot episodes
("pick up the <colour> cube for inspection" until the end of the inspection, then "put cube to the <plate> plate"
with the plate where the camera actually finds the brick afterwards); waits when the source area is empty.
Episodes are staged in recordings/ and appended to datasets/<dataset name> (set in the UI, saved in config.json) by
to_lerobot.py (.venv-lerobot). A pick episode starts with the first motion from rest and is cut right after the dwell at
the inspection pose; a place episode starts with the first motion toward the plate and ends after the arm has been back
at rest for REST_HOLD_S.
STOP holds the arm where it is; "Torque off" makes it limp (it falls if lifted).

Motion: every phase is one blended trajectory (traj.py) through its waypoints - rest/plate -> over the brick -> straight
down; up -> inspection pose; -> over the plate -> release pose; open -> up -> next brick - with the gripper moving
during the arm motion. The arm stops only to grasp, at the inspection pose and to release. The next grasp is planned
in worker processes (planner.py) while the current brick is presented and carried, from a frame in which the arm does
not cover the source area (arm footprint projected into the image), so the arm goes from the plate straight to the next
brick; it returns to rest only when nothing is planned (empty source area, stop requested, brick moved).
Data collection always returns to rest after the place (the place episode ends there, the next pick episode starts
there).
"""
import argparse
import collections
import json
import multiprocessing
import os
import random
import re
import subprocess
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import planner
import recorder
import rig
import traj
import trajlog
import vision

HERE = Path(__file__).resolve().parent
POSES = HERE / "poses.json"
CONFIG = HERE / "config.json"
REC_DIR = HERE / "recordings"
LEROBOT_PY = HERE / ".venv-lerobot/bin/python"
DT = .02                      # 50 Hz goal streaming
JOINT_SPEED = 25.0            # deg/s average for single quintic moves (gripper-only moves, lift-clear)
VMAX = 45.0                   # deg/s cruise joint speed of blended moves (~ the old quintic peak at 25 deg/s average)
AMAX = 120.0                  # deg/s^2 joint acceleration of blended moves
PLATE_SPEED = 20.0            # deg/s cruise for plate hover <-> release pose
GRIP_V, GRIP_A = 60.0, 300.0  # gripper reading units /s, /s^2
GRIP_OPEN, GRIP_CLOSE, GRIP_MIN_HELD = 35.0, 2.0, 6.0
GRASP_Z, HOVER_DZ, DROP_Z, DROP_HOVER_Z = planner.GRASP_Z, planner.HOVER_DZ, planner.DROP_Z, planner.DROP_HOVER_Z
V_DOWN, V_SLOW, SLOW_BELOW = .06, .015, .015   # vertical speed onto the brick (m/s), slow only below 1.5 cm
V_UP = .08                                       # straight up from the table (holding the brick or backing off)
GRIP_CLOSE_T, GRIP_STILL, GRIP_WAIT = .6, .3, 1.0   # close command (s); 'stopped' = < .3 change in 100 ms; max wait (s)
REST_HOLD_S = 2.0             # data collection: the place episode ends after the arm has been at rest this long
DATASET_DIR = HERE / "datasets"
DATASET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PLATES = ["orange", "purple", "green"]
DESTS = PLATES + ["back", "skip"]
DEFAULT_CONFIG = {"routing": {"red": "orange", "orange": "orange", "yellow": "purple", "green": "green",
                              "blue": "purple", "purple": "purple", "white": "skip", "other": "skip"},
                  "dwell_s": 1.5, "plates": {}, "source": None, "dataset": recorder.LEGACY_DATASET}
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
PLATE_BGR = {"orange": (0, 120, 255), "purple": (230, 150, 200), "green": (80, 200, 60)}


class Stopped(Exception):
    pass


class Missed(Exception):
    pass


def smooth(u):
    u = np.clip(u, 0, 1)
    return u ** 3 * (10 + u * (-15 + 6 * u))


class App:
    def __init__(self, args):
        self.args = args
        self.port = args.port
        while True:                                          # wait for the follower (USB unplugged, powered off)
            try:
                self.bus = rig.Bus(args.port)
                cal = self.bus.calib()
                saved = json.loads((rig.CALIB / "top/follower_servo_calibration.json").read_text())
                if any((cal[n]["min"], cal[n]["max"]) != (saved[n]["min"], saved[n]["max"]) for n in rig.NAMES):
                    self.bus.close()
                    raise IOError("servo calibration differs from the follower's (wrong arm on this port?)")
                break
            except Exception as e:
                print(f"waiting for the follower on {args.port}: {e}", flush=True)
                time.sleep(3)
        self.model = rig.JointModel(self.bus.calib())
        self.stop = threading.Event()
        self.auto_stop = threading.Event()
        self.busy, self.auto = False, False
        self.phase, self.msg = "idle", "ready"
        self.readings = self.model.readings(self.bus.positions())
        self.torque = self.bus.torque_state()
        self.dets, self.det_stamp, self.det_dt = [], 0.0, 0.0
        self.selected = None          # base-frame xy of the chosen brick
        self.cmd = None               # last commanded readings
        self.plan = None
        self.holding = None           # brick (dict incl. colour) in the gripper
        self.stats = {"placed": 0, "missed": 0, "skipped": 0}
        self.collect = False
        self.redetect_source = False
        self.cstats = {"cycles": 0, "pick_eps": 0, "place_eps": 0, "discarded": 0, "unverified": 0, "plates": {}}
        self.poses = json.loads(POSES.read_text()) if POSES.exists() else {}
        if "rest" not in self.poses:
            self.poses["rest"] = self.readings.round(2).tolist()
        self.config = {**DEFAULT_CONFIG, **(json.loads(CONFIG.read_text()) if CONFIG.exists() else {})}
        self.config["routing"] = {**DEFAULT_CONFIG["routing"], **self.config["routing"]}
        if args.dataset:
            self.config["dataset"] = self._check_dataset(Path(args.dataset).name, args.views.split(","))
        self.views = [v for v in args.views.split(",") if v]
        self.cams = {v: vision.Camera(getattr(args, v)) for v in dict.fromkeys(["top"] + self.views)}   # unrecorded cameras are not opened
        self.cam = self.cams["top"]
        self.rec = recorder.Recorder(REC_DIR, self.cams, lambda: (self.readings.copy(),
                                                                   (self.cmd if self.cmd is not None else self.readings).copy()),
                                     views=self.views, dataset=self.config["dataset"])
        self._rec_counts, self._rec_counts_t = {}, 0.0
        self.converters = {}                               # dataset name -> to_lerobot.py --watch process
        self._on_motion = None                             # run once when the next streamed motion starts
        self.log = trajlog.TrajLog(HERE / "logs")          # always-on execution log of every job
        self.jpeg = None
        self.r_hist = collections.deque(maxlen=400)        # (time, measured readings): arm pose at a frame's time
        self.det_hist = collections.deque(maxlen=60)       # detection records: stamp, dets, arm footprint in the image
        self._masks = {}
        self.next = None                                   # background planning of the next grasp
        self.verifiers = []                                # threads labelling finished place episodes
        self.cs_lock = threading.Lock()
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"                            # inherited by the planner workers only (numpy is loaded here)
        self.pool = ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn"), initializer=planner.init_worker)
        threading.Thread(target=lambda: list(self.pool.map(planner.warmup, range(12))), daemon=True).start()
        print("loading RF-DETR ...", flush=True)
        self.detector = vision.Detector(self.config.get("det_threshold", .5))
        for f in (self._poll_loop, self._det_loop, self._render_loop):
            threading.Thread(target=f, daemon=True).start()

    def save_config(self):
        CONFIG.write_text(json.dumps(self.config, indent=1))

    # ---------------------------------------------------------------- background loops
    def _poll_loop(self):
        fails = 0
        while True:
            if not self.busy:
                try:
                    with self.bus.lock:
                        self.readings = self.model.readings(self.bus.positions())
                        self.torque = self.bus.torque_state()
                    self.r_hist.append((time.time(), self.readings.copy()))
                    fails = 0
                except Exception as e:
                    fails += 1
                    self.msg = f"bus read error: {e}"
                    if fails >= 10:                                  # e.g. USB re-plugged: reopen the port
                        try:
                            old, self.bus = self.bus, rig.Bus(self.port)
                            old.close()
                            self.msg = "follower bus reconnected"
                        except Exception:
                            time.sleep(1)
            time.sleep(.1)

    def _det_loop(self):
        while True:
            frame, stamp = self.cam.latest()
            if frame is None or stamp <= self.det_stamp:
                time.sleep(.05)
                continue
            t = time.time()
            try:
                if not self.busy:                                   # the arm may hide plates / tape while moving
                    plates = vision.detect_plates(frame)
                    want_src = not self.config["source"] or self.redetect_source
                    src = vision.detect_source(frame) if want_src else None
                    first = (plates and not self.config["plates"]) or src is not None
                    if plates:
                        self.config["plates"].update(plates)
                    if src is not None:                             # locked once found; button re-detects
                        self.config["source"], self.redetect_source = src, False
                    if first or time.time() - getattr(self, "_saved", 0) > 30:
                        self.save_config(); self._saved = time.time()
                dets = self.detector(frame)
                for d in dets:
                    d.update(vision.fit_brick(d["mask"]))
                    ys, xs = np.nonzero(d["mask"])
                    d["uv"] = (float(xs.mean()), float(ys.mean()))
                    d["box_uv"] = rig.project(vision.box_corners(d["x"], d["y"], d["yaw"], d["L"], d["W"]))[0]
                    d["color"] = vision.brick_color(frame, d["mask"])
                    d["in_source"] = bool(self.config["source"]) and vision.inside(self.config["source"], (d["x"], d["y"]))
            except Exception as e:
                traceback.print_exc()
                self.msg = f"detection error: {e}"
                time.sleep(1)
                continue
            try:
                fp = rig.arm_footprint(self.model, self._readings_at(stamp))
            except Exception:
                fp = np.ones((480, 640), bool)                      # unknown arm pose: treat the view as blocked
            self.det_hist.append({"stamp": stamp, "dets": dets, "fp": fp, "occ": {}})
            self.dets, self.det_stamp, self.det_dt = dets, stamp, time.time() - t

    def _readings_at(self, stamp):
        """Arm readings around a frame's time (latency unknown: a short window around the stamp)."""
        hist = list(self.r_hist)
        if not hist:
            return [self.readings]
        ts = np.array([h[0] for h in hist])
        out = []
        for t in (stamp - .25, stamp - .1, stamp + .05):
            out.append(hist[int(np.argmin(np.abs(ts - t)))][1])
        return out

    def _region_mask(self, regions):
        """Image mask of table regions ("source", "plates"), slightly enlarged."""
        key = (tuple(regions), json.dumps(self.config.get("source")), json.dumps({k: v["xy"] for k, v in self.config["plates"].items()}))
        if key not in self._masks:
            m = np.zeros((480, 640), np.uint8)
            polys = []
            if "source" in regions and self.config.get("source"):
                polys.append(np.array(self.config["source"]))
            if "plates" in regions:
                a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                for p in self.config["plates"].values():
                    polys.append(np.c_[p["xy"][0] + (p["r"] + .01) * np.cos(a), p["xy"][1] + (p["r"] + .01) * np.sin(a)])
            for poly in polys:
                uv, _ = rig.project(np.c_[poly, np.zeros(len(poly))])
                cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 255)
            self._masks[key] = cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0
        return self._masks[key]

    def _clear_view(self, rec, regions):
        k = tuple(regions)
        if k not in rec["occ"]:
            rec["occ"][k] = bool((rec["fp"] & self._region_mask(regions)).any())
        return not rec["occ"][k]

    def _scene(self, after, regions, timeout=10.0, stoppable=True, first=False, cancel=None):
        """Detection record from a frame newer than `after` in which the arm does not cover `regions` (None on timeout)."""
        end = time.time() + timeout
        while True:
            if stoppable:
                self._check_stop()
            if cancel is not None and cancel.get("cancel"):
                return None
            recs = [r for r in list(self.det_hist) if r["stamp"] > after and self._clear_view(r, regions)]
            if recs:
                return recs[0] if first else recs[-1]
            if time.time() >= end:
                return None
            time.sleep(.05)

    def _scene_before(self, t, regions):
        recs = [r for r in list(self.det_hist) if r["stamp"] < t and self._clear_view(r, regions)]
        return recs[-1] if recs else None

    def dest(self, color):
        return self.config["routing"].get(color, "skip")

    def selected_det(self):
        if self.selected is None:
            return None
        best = min(self.dets, key=lambda d: np.hypot(d["x"] - self.selected[0], d["y"] - self.selected[1]), default=None)
        if best is not None and np.hypot(best["x"] - self.selected[0], best["y"] - self.selected[1]) < .025:
            return best
        return None

    def _render_loop(self):
        while True:
            frame, _ = self.cam.latest()
            if frame is None:
                time.sleep(.1)
                continue
            img = frame.copy()
            src = self.config.get("source")
            if src:
                uv, _ = rig.project(np.c_[np.array(src), np.zeros(len(src))])
                cv2.polylines(img, [uv.astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
            for name, p in self.config["plates"].items():
                (u, v), (a, b), ang = p["ellipse"]
                cv2.ellipse(img, ((u, v), (a, b), ang), PLATE_BGR.get(name, (255, 255, 255)), 1, cv2.LINE_AA)
                cv2.putText(img, name, (int(u) - 25, int(v)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, name, (int(u) - 25, int(v)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            sel = self.selected_det()
            for i, d in enumerate(self.dets):
                col = (0, 255, 255) if d is sel else ((255, 200, 0) if d["in_source"] else (160, 160, 160))
                over = img.copy(); over[d["mask"]] = col
                img = cv2.addWeighted(over, .3, img, .7, 0)
                uv = d["box_uv"].astype(int)
                for a, b in BOX_EDGES:
                    cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, 2 if d is sel else 1, cv2.LINE_AA)
                label = f"{i} {d['color']}>{self.dest(d['color'])}"
                org = (int(d["uv"][0]) + 14, int(d["uv"][1]) - 14)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, .45, col, 1, cv2.LINE_AA)
            plan = self.plan
            if plan is not None:
                uv, _ = rig.project(np.array([p["gp_base"] for p in plan["descent"]]))
                cv2.polylines(img, [uv.astype(np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)
                juv, _ = rig.project(np.array(plan["jaw_segment"]))
                cv2.line(img, tuple(juv[0].astype(int)), tuple(juv[1].astype(int)), (255, 0, 255), 3, cv2.LINE_AA)
                cv2.circle(img, tuple(juv[0].astype(int)), 5, (0, 0, 255), -1)          # fixed jaw side
            try:
                tuv, _ = rig.project(self.model.tip(self.readings))
                cv2.drawMarker(img, tuple(tuv[0].astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            except Exception:
                pass
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.jpeg = buf.tobytes()
            time.sleep(1 / 15)

    # ---------------------------------------------------------------- planning
    def _plan_many(self, bricks, dets, r_ref):
        """Grasp plans for several bricks of one scene, all jaw candidates in parallel; None where unreachable."""
        r_ref = np.asarray(r_ref, float).tolist()
        futs = []
        for d in bricks:
            dd = {k: d[k] for k in ("x", "y", "yaw", "L", "W")}
            others = [(o["x"], o["y"]) for o in dets if o is not d]
            futs.append([self.pool.submit(planner.grasp_candidate, self.model.cal, dd, others, a, r_ref)
                         for a in planner.jaw_candidates(dd)])
        out = []
        for d, fs in zip(bricks, futs):
            results = [r for r in (f.result() for f in fs) if r is not None]
            out.append(self._finish_plan(d, results) if results else None)
        return out

    def _finish_plan(self, d, results):
        best = min(results, key=lambda r: r["score"])
        best["brick"] = {k: d[k] for k in ("x", "y", "yaw", "L", "W", "iou", "conf", "color")}
        best["alternatives"] = [{k: round(r[k], 1) for k in ("jaw_deg", "rot_err_deg", "neighbour_risk", "score")} for r in results]
        warn = []
        if best["neighbour_risk"] > 0:
            warn.append("an open jaw passes close to a neighbouring brick")
        if best["rot_err_deg"] > 12:
            warn.append(f"gripper tilted {best['rot_err_deg']:.0f} deg from vertical")
        if "inspect" not in self.poses:
            warn.append("record the inspection pose before picking")
        best["warnings"] = warn
        return best

    def plan_for(self, d, dets=None, r_ref=None):
        """Top-down grasp of detection d + vertical approach path, or ValueError."""
        plan = self._plan_many([d], self.dets if dets is None else dets, self.readings if r_ref is None else r_ref)[0]
        if plan is None:
            raise ValueError("no reachable top-down grasp for this brick")
        return plan

    def _drops(self):
        """Release poses over every visible, reachable plate (planned in parallel, cached)."""
        cache = self.__dict__.setdefault("_drop_cache", {})
        insp = self.poses.get("inspect", self.readings)
        futs = {}
        for plate, p in self.config["plates"].items():
            key = (plate, round(p["xy"][0], 2), round(p["xy"][1], 2), tuple(np.round(insp, 0)))
            if key not in cache:
                futs[key] = self.pool.submit(planner.drop_plan, self.model.cal, plate, p, np.asarray(insp, float).tolist())
        for key, f in futs.items():
            try:
                cache[key] = f.result()
            except ValueError:
                cache[key] = None
        out = {}
        for plate, p in self.config["plates"].items():
            key = (plate, round(p["xy"][0], 2), round(p["xy"][1], 2), tuple(np.round(insp, 0)))
            if cache.get(key) is not None:
                out[plate] = cache[key]
        return out

    def plan_drop(self, plate):
        if plate not in self.config["plates"]:
            raise ValueError(f"{plate} plate not seen by the camera")
        drop = self._drops().get(plate)
        if drop is None:
            raise ValueError(f"{plate} plate is out of reach")
        return drop

    # ---------------------------------------------------------------- motion primitives
    def _ensure_torque(self):
        if not all(self.torque):
            self.bus.torque_on()
            self.torque = self.bus.torque_state()
        if self.cmd is None:
            self.cmd = self.readings.copy()

    def _check_stop(self):
        if self.stop.is_set():
            self._hold()
            raise Stopped()

    def _read_state(self):
        """Measured readings (+ speed, load) and a log sample."""
        try:
            pos, spd, load = self.bus.state()
        except IOError:
            pos, spd, load = self.bus.positions(), None, None
        self.readings = self.model.readings(pos)
        self.r_hist.append((time.time(), self.readings.copy()))
        self.log.sample(self.cmd if self.cmd is not None else self.readings, self.readings, spd, load)
        return spd, load

    def _stream(self, traj, marks=None):
        """Stream goal readings at 50 Hz; marks: sample index -> callables run once that sample is sent."""
        t0 = time.time()
        for k, r in enumerate(traj):
            self._check_stop()
            if k == 0 and self._on_motion is not None:       # e.g. start the episode recording with the motion
                fn, self._on_motion = self._on_motion, None
                fn()
                t0 = time.time()
            self.bus.goals(self.model.ticks(r))
            self.cmd = np.array(r)
            self._read_state()
            for fn in (marks or {}).get(k, ()):
                fn()
            wait = t0 + (k + 1) * DT - time.time()
            if wait > 0:
                time.sleep(wait)

    def _hold(self):
        pos = self.bus.positions()
        self.bus.goals(pos)
        self.readings = self.model.readings(pos)
        self.cmd = self.readings.copy()

    def _duration(self, r0, r1, speed=JOINT_SPEED):
        deg = np.abs(np.asarray(r1)[:5] - np.asarray(r0)[:5]) / 100 * np.degrees(self.model.half[:5])
        grip = abs(r1[5] - r0[5]) / 60.0
        return max(deg.max() / speed, grip, .6)

    def _move(self, r1, T=None, speed=JOINT_SPEED, check_z=True):
        r0 = self.cmd.copy()
        r1 = np.asarray(r1, float)
        T = T or self._duration(r0, r1, speed)
        n = max(int(T / DT), 1)
        self.log.segment("move", self.msg, T=round(T, 3), speed=speed, r0=r0, r1=r1)
        if check_z:
            low = lambda r: rig.link_points(self.model.q(r))[:, 2].min() - rig.Z_TABLE
            inner = min(low(r0 + (r1 - r0) * smooth(u)) for u in np.linspace(.15, .85, 15))
            if inner < min(.02, low(r0), low(r1)) - .005:
                raise ValueError(f"move refused: the arm would pass {inner*1000:.0f} mm above the table")
        self._stream([r0 + (r1 - r0) * smooth((k + 1) / n) for k in range(n)])

    def _settle(self, t=.4):
        self.log.segment("settle", self.msg, T=round(t, 3))
        end = time.time() + t
        while time.time() < end:
            self._check_stop()
            self._read_state()
            time.sleep(DT)

    def _go(self, wps, check_z=True):
        """One blended move from the current command through waypoints, stopping only at the last one.

        wps: dicts with r (6 readings), optional speed (cruise deg/s, default VMAX), T (minimum segment duration, s),
        msg (status shown once the waypoint is reached), mark (callable run when it is reached)."""
        dpu = np.degrees(self.model.half[:5]) / 100                     # degrees per reading unit
        pts, seg_T, at = [self.cmd.copy()], [], []
        for w in wps:
            r = np.asarray(w["r"], float)
            if np.abs(r - pts[-1]).max() > 1e-3:
                d = np.abs(r - pts[-1])
                seg_T.append(max((d[:5] * dpu).max() / w.get("speed", VMAX), d[5] / GRIP_V, w.get("T", 0.0)))
                pts.append(r)
            at.append(len(pts) - 1)
        marks = {}
        if len(pts) > 1:
            vmax = np.r_[VMAX / dpu, GRIP_V]
            amax = np.r_[AMAX / dpu, GRIP_A]
            path, knot = traj.blend(pts, seg_T, vmax, amax, dt=DT)
            if check_z:
                self._check_table(pts, path, knot)
        else:
            path, knot = np.zeros((0, 6)), [0]
        early = []
        for w, i in zip(wps, at):
            fns = []
            if "msg" in w:
                fns.append(lambda m=w["msg"]: setattr(self, "msg", m))
            if "mark" in w:
                fns.append(w["mark"])
            (early if i == 0 else marks.setdefault(int(knot[i]), [])).extend(fns)
        self.log.segment("blend", self.msg, T=round(len(path) * DT, 3), n=len(pts), seg_T=np.round(seg_T, 3),
                         knot_t=np.round((np.asarray(knot) + 1) * DT, 3), waypoints=np.round(pts, 2),
                         msgs=[w.get("msg", "") for w in wps])
        for fn in early:
            fn()
        self._stream(path, marks)

    def _check_table(self, pts, path, knot):
        """Refuse a move whose links dip toward the table between waypoints (more than 5 mm below the lower end,
        whenever that is below 2 cm)."""
        low = lambda r: rig.link_points(self.model.q(r))[:, 2].min() - rig.Z_TABLE
        zk = [low(p) for p in pts]
        for i in range(len(pts) - 1):
            lim = min(.02, zk[i], zk[i + 1]) - .005
            a, b = (int(knot[i]) if i else 0), int(knot[i + 1])
            for j in range(a + 1, b, 3):
                if low(path[j]) < lim:
                    raise ValueError(f"move refused: the arm would pass {low(path[j]) * 1000:.0f} mm above the table")

    @staticmethod
    def _vertical(path, grip, down=True):
        """Waypoints of a vertical path (hover <-> grasp) after its first point: down fast and slow only in the last
        1.5 cm; up fast."""
        seq = path if down else path[::-1]
        out = []
        for prev, p in zip(seq[:-1], seq[1:]):
            a, b = prev["dz"], p["dz"]
            v = (V_SLOW if min(a, b) < SLOW_BELOW else V_DOWN) if down else V_UP
            out.append({"r": np.r_[p["r"], grip], "T": abs(a - b) / v})
        return out

    def _close_gripper(self, arm_r):
        """Close quickly, then wait only until the gripper reading stops changing (on the brick, or fully closed)."""
        self.msg = "closing gripper"
        self._move(np.r_[arm_r, GRIP_CLOSE], T=GRIP_CLOSE_T, check_z=False)
        self.log.segment("settle", "closing gripper (until it stops)", T=GRIP_WAIT)
        t0, hist = time.time(), []
        while time.time() - t0 < GRIP_WAIT:
            self._check_stop()
            self._read_state()
            hist.append(self.readings[5])
            if len(hist) >= 5 and max(hist[-5:]) - min(hist[-5:]) < GRIP_STILL:
                break
            time.sleep(DT)
        self.log.event("grip_closed", wait_s=round(time.time() - t0, 3), gripper=float(self.readings[5]))

    def _path(self, path, grip, down=True):
        self._go(self._vertical(path, grip, down))

    def _lift_clear(self):
        """If the gripper is low, lift it 6 cm straight up before a joint-space move."""
        q = self.model.q(self.cmd)
        if rig.link_points(q)[:, 2].min() - rig.Z_TABLE > .05:
            return
        G = rig.gripper_T(q)
        q2, pe, _ = rig.ik(self.model, rig.point(G, rig.GP) + (0, 0, .06), G[:3, :3], q)
        if pe < .003:
            self._move(np.r_[self.model.r(q2), self.cmd[5]], speed=20, check_z=False)

    # ---------------------------------------------------------------- task steps
    def _log_plan(self, plan):
        self.log.event("plan", brick=plan["brick"], jaw_deg=plan["jaw_deg"], grasp_tilt_deg=plan["rot_err_deg"],
                       approach_tilt_deg=plan.get("approach_tilt_deg"), neighbour_risk=plan["neighbour_risk"],
                       descent=[{"dz": p["dz"], "r": p["r"]} for p in plan["descent"]])

    def _approach_wps(self, plan):
        """Over the brick (gripper opening on the way) and straight down to the grasp, without stopping at the hover."""
        path = plan["descent"]
        return ([{"r": np.r_[path[0]["r"], GRIP_OPEN], "msg": f"descending onto the {plan['brick']['color']} brick"}]
                + self._vertical(path, GRIP_OPEN, down=True))

    def _pick(self, plan, approached=False):
        """[Approach and descend] -> close -> check. Raises Missed (after backing off upward) if the jaws close on nothing."""
        path = plan["descent"]
        if not approached:
            self._log_plan(plan)
            self._lift_clear()
            self.msg = f"moving above the {plan['brick']['color']} brick"
            self._go(self._approach_wps(plan))
        self._close_gripper(path[-1]["r"])
        g = self.readings[5]
        _, load = self._read_state()
        self.log.event("grasp_check", gripper=g, gripper_load=None if load is None else int(load[5]), held=bool(g >= GRIP_MIN_HELD))
        if g < GRIP_MIN_HELD:
            self.log.event("missed", brick=plan["brick"])
            self.msg = f"missed: gripper closed to {g:.1f} - backing off"
            self._move(np.r_[path[-1]["r"], GRIP_OPEN], T=.6, check_z=False)
            self._path(path, GRIP_OPEN, down=False)
            raise Missed(f"missed the {plan['brick']['color']} brick (gripper closed to {g:.1f})")
        self.holding = plan["brick"]

    def _lift_present(self, plan, on_lifted=None):
        """Straight up out of the source area and on to the inspection pose in one motion."""
        self.msg = f"holding (gripper {self.readings[5]:.1f}) - lifting"
        wps = self._vertical(plan["descent"], GRIP_CLOSE, down=False)
        wps[-1]["msg"] = "presenting"
        if on_lifted is not None:
            wps[-1]["mark"] = on_lifted
        wps.append({"r": np.r_[self.poses["inspect"][:5], GRIP_CLOSE]})
        self._go(wps)
        self.phase, self.msg = "presenting", f"presenting the {self.holding['color']} brick (gripper {self.readings[5]:.1f})"

    def _carry(self, drop, dest):
        """Inspection pose -> over the plate -> release pose, passing the hover point without stopping."""
        self.log.event("drop_plan", **drop)
        self.msg = f"to the {dest} plate"
        g = self.cmd[5]
        self._go([{"r": np.r_[drop["hover_r"], g]}, {"r": np.r_[drop["drop_r"], g], "speed": PLATE_SPEED}])

    def _leave_plate(self, drop, dest, tail, on_left=None):
        """Open the gripper (arm still), rise to the plate hover and continue with `tail` waypoints in one motion."""
        wps = [{"r": np.r_[drop["drop_r"], GRIP_OPEN], "msg": f"released on the {dest} plate",
                "mark": lambda: setattr(self, "holding", None)},
               {"r": np.r_[drop["hover_r"], GRIP_OPEN], "speed": PLATE_SPEED}]
        if on_left is not None:
            wps[-1]["mark"] = on_left
        self.msg = f"releasing on the {dest} plate"
        self._go(wps + list(tail))
        self.holding = None

    def _rest_wp(self):
        return {"r": np.asarray(self.poses["rest"], float), "msg": "at rest"}

    def _place(self, dest, drop=None):
        """Release the held brick on a plate (dest) or back where it came from ('back'); ends at rest."""
        if dest == "back":
            path = self.plan["descent"]
            place = [p for p in path if p["dz"] >= .007]          # release 7 mm above the pick height
            self.msg = "returning the brick"
            g = self.cmd[5]
            self._go([{"r": np.r_[path[0]["r"], g]}] + self._vertical(place, g, down=True))
            self._move(np.r_[place[-1]["r"], GRIP_OPEN], T=.8, check_z=False)
            self.holding = None
            self._go(self._vertical(place, GRIP_OPEN, down=False) + [self._rest_wp()])
            return
        drop = drop or self.plan_drop(dest)
        self._carry(drop, dest)
        self.msg = f"releasing on the {dest} plate"
        self._leave_plate(drop, dest, [self._rest_wp()])

    def _rest(self):
        self._lift_clear()
        self.msg = "going to rest"
        self._go([self._rest_wp()])

    # ---------------------------------------------------------------- jobs (run in the motion thread)
    def run(self, name, fn):
        if self.busy:
            raise ValueError("busy")
        self.busy, self.phase, self.msg = True, name, name + " ..."
        self.stop.clear()

        self.log.start(name, joint_speed=JOINT_SPEED, vmax=VMAX, amax=AMAX, plate_speed=PLATE_SPEED, dt=DT,
                       v_down=V_DOWN, v_slow=V_SLOW, slow_below=SLOW_BELOW, v_up=V_UP, grip_close_t=GRIP_CLOSE_T,
                       grip=[GRIP_OPEN, GRIP_CLOSE], grasp_z=GRASP_Z, hover_dz=HOVER_DZ, drop_z=[DROP_Z, DROP_HOVER_Z],
                       dwell_s=self.config["dwell_s"], poses=self.poses, readings=self.readings)

        def job():
            outcome, info = "ok", ""
            try:
                with self.bus.lock:
                    self.cmd = None
                    self._on_motion = None
                    self._ensure_torque()
                    fn()
                if self.phase == name:
                    self.phase = "idle"
            except Stopped:
                outcome = "stopped"
                self.phase, self.msg = "stopped", "stopped: holding position"
            except Exception as e:
                outcome, info = "error", f"{type(e).__name__}: {e}"
                self.log.event("error", error=info, trace=traceback.format_exc())
                traceback.print_exc()
                try:
                    with self.bus.lock:
                        self._hold()
                except Exception:
                    pass
                self.phase, self.msg = "error", f"{name}: {e}"
            finally:
                self._on_motion = None
                self._cancel_next()
                if self.rec.active is not None:                  # interrupted mid-episode: drop it
                    self.rec.discard(self.rec.cut(), "interrupted")
                    self.log.event("episode", action="discard", reason="interrupted")
                    self._cs("discarded")
                for t in self.verifiers:                         # label the last place episode before closing the log
                    t.join(20)
                self.verifiers = []
                self.log.close(outcome, info=info, msg=self.msg, stats=self.stats, cstats=self.cstats)
                self.busy, self.auto, self.collect = False, False, False
        threading.Thread(target=job, daemon=True).start()

    def _cs(self, key, plate=None):
        with self.cs_lock:
            if plate is None:
                self.cstats[key] += 1
            else:
                self.cstats["plates"][plate] = self.cstats["plates"].get(plate, 0) + 1

    def job_pick(self):
        if "inspect" not in self.poses:
            raise ValueError("record the inspection pose first")
        try:
            self._pick(self.plan)
        except Missed as e:
            self.stats["missed"] += 1
            raise ValueError(str(e))
        self._lift_present(self.plan)

    def job_place(self, dest=None):
        if self.holding is None:
            raise ValueError("not holding a brick")
        dest = dest or self.dest(self.holding["color"])
        if dest == "skip":
            dest = "back"
        self._place(dest)
        self.stats["placed"] += 1
        self.msg = f"placed ({dest}), at rest"

    def _fresh_dets(self, cycles=2, timeout=8.0):
        """Detections from frames taken after now (the arm is still), waiting `cycles` detector runs."""
        t0, end = time.time(), time.time() + timeout
        seen = 0
        last = self.det_stamp
        while time.time() < end:
            self._check_stop()
            if self.det_stamp > max(last, t0):
                last = self.det_stamp
                seen += 1
                if seen >= cycles:
                    dets = list(self.dets)
                    self.log.event("wait", what="detections", seconds=round(time.time() - t0, 3))
                    self._log_scene(dets)
                    return dets
            time.sleep(.05)
        raise ValueError("no fresh detections from the camera")

    def _log_scene(self, dets, **extra):
        self.log.event("scene", bricks=[{k: d[k] for k in ("color", "x", "y", "yaw", "conf", "iou", "in_source")} for d in dets],
                       **extra)

    def _choose(self, todo, failed, dets, r_ref, what="grasp"):
        """Nearest brick with a reachable plan (preferring no neighbour in the jaw sweep); unplannable -> failed.
        Bricks are planned three at a time, all jaw candidates in parallel."""
        plan, chosen, t0 = None, None, time.time()
        order = sorted(todo, key=lambda d: np.hypot(d["x"], d["y"]))
        for i in range(0, len(order), 3):
            wave = order[i:i + 3]
            for d, p in zip(wave, self._plan_many(wave, dets, r_ref)):
                if p is None:
                    failed.append((d["x"], d["y"]))
                    self.stats["skipped"] += 1
                    continue
                if plan is None or (p["neighbour_risk"] == 0 and plan["neighbour_risk"] > 0):
                    plan, chosen = p, d
                if p["neighbour_risk"] == 0:
                    break
            if plan is not None and plan["neighbour_risk"] == 0:
                break
        self.log.event("planning", what=what, seconds=round(time.time() - t0, 3), candidates=len(todo),
                       chosen=None if chosen is None else {k: chosen[k] for k in ("color", "x", "y")})
        return plan, chosen

    def _regions(self, rec):
        """Brick colours per region (each plate, the source area, the rest of the table) in a detection record;
        bricks under the arm's footprint (e.g. in the gripper) are ignored."""
        out = {k: {} for k in PLATES + ["source", "table"]}
        for d in rec["dets"]:
            u, v = int(np.clip(d["uv"][0], 0, 639)), int(np.clip(d["uv"][1], 0, 479))
            if rec["fp"][v, u]:
                continue
            where = "source" if d["in_source"] else "table"
            for name, p in self.config["plates"].items():
                if np.hypot(d["x"] - p["xy"][0], d["y"] - p["xy"][1]) < p["r"] + .005:
                    where = name
            out[where][d["color"]] = out[where].get(d["color"], 0) + 1
        return out

    @staticmethod
    def _landed(before, after, color, target):
        """Where the released brick ended up: (plate or None, verified)."""
        gained = [k for k in after if after[k].get(color, 0) > before[k].get(color, 0) and k != "source"]
        plates = [k for k in gained if k in PLATES]
        if len(plates) == 1:
            return plates[0], True
        if "table" in gained and not plates:
            return None, True                       # fell next to the plates
        return target, False                        # not seen (e.g. green brick on the green plate): assume target

    # ---------------------------------------------------------------- auto / data collection cycles
    def _todo(self, dets, collect, failed):
        ok = (lambda d: d["color"] in vision.COLORS[:6]) if collect else (lambda d: self.dest(d["color"]) != "skip")
        return [d for d in dets if d["in_source"] and ok(d)
                and all(np.hypot(d["x"] - f[0], d["y"] - f[1]) > .02 for f in failed)]

    def _start_next(self, collect, failed, r_ref):
        """Plan the next grasp in the background from the first frame that shows the source area free of the arm."""
        self._cancel_next()
        job = {"t": time.time(), "result": None, "done": threading.Event(), "cancel": False}
        self.next = job

        def work():
            try:
                rec = self._scene(job["t"], ["source"], timeout=20, stoppable=False, cancel=job)
                if rec is None:
                    return
                dets = rec["dets"]
                todo = self._todo(dets, collect, failed)
                self._log_scene(dets, background=True, wait=round(rec["stamp"] - job["t"], 3))
                plan, chosen = self._choose(todo, failed, dets, r_ref, what="next grasp (background)") if todo else (None, None)
                job["result"] = {"plan": plan, "chosen": chosen, "stamp": rec["stamp"], "empty": not todo}
            except Exception as e:
                self.log.event("error", error=f"background planning: {type(e).__name__}: {e}", trace=traceback.format_exc())
            finally:
                job["done"].set()
        threading.Thread(target=work, daemon=True).start()

    def _cancel_next(self):
        if self.next is not None:
            self.next["cancel"] = True
        self.next = None

    def _take_next(self, wait):
        """The background plan if ready within `wait` s and its brick is still where it was; else None."""
        job, self.next = self.next, None
        if job is None:
            return None
        t0 = time.time()
        while not job["done"].wait(.05):
            self._check_stop()
            if time.time() - t0 > wait:
                job["cancel"] = True
                self.log.event("next_plan", ready=False, waited=round(time.time() - t0, 3))
                return None
        res = job["result"]
        ok = bool(res and res["plan"]) and self._still_there(res)
        self.log.event("next_plan", ready=True, waited=round(time.time() - t0, 3), have_plan=bool(res and res["plan"]),
                       valid=ok, planned_after=round(time.time() - job["t"], 3))
        return res if ok else None

    def _still_there(self, res):
        """Is the planned brick still in place in the newest view of the source area?"""
        rec = self._scene(res["stamp"], ["source"], timeout=0, stoppable=False)
        if rec is None:
            return True
        c = res["chosen"]
        period = np.pi / 2 if c["L"] == c["W"] else np.pi
        for d in rec["dets"]:
            dyaw = abs((d["yaw"] - c["yaw"] + period / 2) % period - period / 2)
            if np.hypot(d["x"] - c["x"], d["y"] - c["y"]) < .012 and dyaw < np.radians(10):
                return True
        return False

    def _verify_place(self, ep, before, color, target, meta, after_t):
        """Label a finished place episode with the plate the camera finds the brick on (runs beside the next pick)."""
        try:
            rec = self._scene(after_t, ["plates"], timeout=15, stoppable=False, first=True)
            if before is None or rec is None:
                landed, verified = target, False
            else:
                landed, verified = self._landed(self._regions(before), self._regions(rec), color, target)
            self.log.event("landing_check", before_age=None if before is None else round(after_t - before["stamp"], 2),
                           after_wait=None if rec is None else round(rec["stamp"] - after_t, 2))
            if landed is None:
                self.rec.discard(ep, "not on a plate")
                self.log.event("episode", action="discard", reason="not on a plate", target=target)
                self._cs("discarded")
                self.msg = f"the {color} brick missed the plates - place episode discarded"
                return
            bad = self.rec.commit(ep, f"put cube to the {landed} plate", {**meta, "landed": landed, "verified": verified})
            if bad:
                self._cs("discarded")
                self.log.event("episode", action="discard", reason=f"camera stalled: {bad}")
                self.msg = f"place episode discarded: camera {', '.join(bad)} stalled"
                return
            self.log.event("episode", action="commit", task=f"put cube to the {landed} plate", target=target,
                           landed=landed, verified=verified)
            self._cs("place_eps")
            if not verified:
                self._cs("unverified")
            self._cs(None, plate=landed)
        except Exception as e:
            self.log.event("error", error=f"landing check: {type(e).__name__}: {e}", trace=traceback.format_exc())

    def _place_to_rest(self, drop, target, color, meta, before):
        """Data collection: release, rise over the plate and return to rest in one motion; the place episode ends at
        rest, so every pick episode starts from the rest pose. Then takes the grasp planned in the background (if its
        brick is still there). Returns (plan, chosen) or (None, None)."""
        left = {}
        self._leave_plate(drop, target, [self._rest_wp()], on_left=lambda: left.setdefault("t", time.time()))
        self.msg = f"at rest - ending the episode in {REST_HOLD_S:g} s"
        self._settle(REST_HOLD_S)                           # the episode ends after the arm has rested REST_HOLD_S
        ep = self.rec.cut()
        th = threading.Thread(target=self._verify_place,
                              args=(ep, before, color, target, meta, left.get("t", time.time()) + .3), daemon=True)
        th.start()
        self.verifiers = [t for t in self.verifiers if t.is_alive()] + [th]
        self.stats["placed"] += 1
        nxt = None
        if self.auto_stop.is_set():
            self._cancel_next()
        elif self.next is not None:
            self.msg = "at rest - next grasp"
            nxt = self._take_next(wait=6.0)
        self.log.event("cycle_end", placed=self.stats["placed"], next_ready=nxt is not None, via_rest=True)
        self.log.flush()
        return (nxt["plan"], nxt["chosen"]) if nxt else (None, None)

    def _cycles(self, collect):
        """Auto / data collection: pick -> present -> place, planning the next brick during the place. Auto: the arm
        goes from the plate straight to the next brick (to rest only when nothing is planned). Data collection: back to
        rest after every place, so both episodes start and end at fixed poses."""
        if "inspect" not in self.poses:
            raise ValueError("record the inspection pose first")
        if collect:
            bad = [v for v, ok in self.rec.cameras_ok().items() if not ok]
            if bad:
                raise ValueError(f"no frames from camera(s): {', '.join(bad)}")
            self._start_converter()
        tag = "collecting" if collect else "auto"
        t0 = time.time()
        drops = self._drops()
        self.log.event("planning", what="drops", seconds=round(time.time() - t0, 3))
        if not drops:
            raise ValueError("no plate reachable / visible")
        failed, missed, empty = [], [], 0
        self._rest()
        plan = chosen = None
        approached = False                  # the last move already brought the open gripper down onto `plan`'s brick
        while True:
            if plan is None:                # at rest: look and plan
                if self.auto_stop.is_set():
                    break
                self.phase, self.msg = tag, "looking at the source area"
                dets = self._fresh_dets()
                if self.auto_stop.is_set():
                    break
                todo = self._todo(dets, collect, failed)
                if not todo:
                    if collect:
                        self.msg = "waiting for bricks in the source area"
                        failed.clear()                       # bricks put back by hand get a new chance
                        self._settle(1.0)
                        continue
                    empty += 1
                    if empty >= 3:
                        left = sum(d["in_source"] for d in dets)
                        self.msg = "source area empty" if not left else f"done: {left} brick(s) left that are skipped or failed"
                        break
                    continue
                empty = 0
                plan, chosen = self._choose(todo, failed, dets, self.readings)
                if plan is None:
                    continue
            color = chosen["color"]
            target = random.choice(sorted(drops)) if collect else self.dest(color)
            self.plan, self.selected = plan, (chosen["x"], chosen["y"])
            meta = {"brick": plan["brick"], "jaw_deg": plan["jaw_deg"], "tilt_deg": plan["rot_err_deg"], "target_plate": target}
            if target in drops:
                meta["drop"] = {k: drops[target][k] for k in ("xy", "inset_mm", "tilt_deg")}
            # ---- episode 1: pick + present, recorded from the first motion from rest (auto never records)
            if collect:
                self._on_motion = self._start_episode
            try:
                self._pick(plan, approached=approached)
            except Missed:
                self._on_motion = None
                if collect:
                    self.rec.discard(self.rec.cut(), "missed")
                    self.log.event("episode", action="discard", reason="missed")
                    self._cs("discarded")
                self.stats["missed"] += 1
                spot = (chosen["x"], chosen["y"])
                if any(np.hypot(spot[0] - m[0], spot[1] - m[1]) < .03 for m in missed):
                    failed.append(spot)                     # second miss at the same spot: skip this brick
                    self.stats["skipped"] += 1
                missed.append(spot)
                self._rest()
                plan, approached = None, False
                continue
            approached = False
            r_ref = (self.poses["rest"] if collect or target not in drops       # where the next grasp starts from
                     else drops[target]["hover_r"] + [GRIP_OPEN])
            self._lift_present(plan, on_lifted=lambda: self._start_next(collect, failed, r_ref))
            self.phase = tag
            self._settle(float(self.config["dwell_s"]))
            ep = self.rec.cut() if collect else None            # the pick episode ends right after the dwell
            if self.readings[5] < GRIP_MIN_HELD:                # dropped while presenting
                if collect:
                    self.rec.discard(ep, "dropped")
                    self.log.event("episode", action="discard", reason="dropped while presenting")
                    self._cs("discarded")
                self.holding = None
                self._cancel_next()
                self._rest()
                plan = None
                continue
            if collect:
                bad = self.rec.commit(ep, f"pick up the {color} cube for inspection", meta)
                if bad:
                    self._cs("discarded")
                    self.log.event("episode", action="discard", reason=f"camera stalled: {bad}")
                    self.msg = f"pick episode discarded: camera {', '.join(bad)} stalled"
                else:
                    self.log.event("episode", action="commit", task=f"pick up the {color} cube for inspection")
                    self._cs("pick_eps")
            if target not in drops:                             # auto mode, routed "back" (or the plate vanished)
                self._cancel_next()
                self._place("back")
                self.stats["placed"] += 1
                plan = None
                self.log.event("cycle_end", placed=self.stats["placed"])
                self.log.flush()
                continue
            # ---- episode 2: carry to the plate, release, back to rest (recorded from the first motion toward the plate)
            if collect:
                self._on_motion = self.rec.start
            drop = drops[target]
            self._carry(drop, target)
            before = self._scene_before(time.time(), ["plates"])     # plate contents before the release
            if collect:
                plan, chosen = self._place_to_rest(drop, target, color, meta, before)
                approached = False
                continue
            nxt = None
            if self.auto_stop.is_set():
                self._cancel_next()
            elif self.next is not None:
                if not self.next["done"].is_set():               # not planned yet: release, then give it a moment
                    self.msg = f"releasing on the {target} plate"
                    self._move(np.r_[drop["drop_r"], GRIP_OPEN], T=.6, check_z=False)
                    self.holding = None
                nxt = self._take_next(wait=6.0)

            def left_plate(nxt=nxt, color=color, target=target, meta=meta, before=before):
                self.msg = f"moving above the {nxt['chosen']['color']} brick" if nxt else "going to rest"
                if collect:
                    ep = self.rec.cut()
                    th = threading.Thread(target=self._verify_place,
                                          args=(ep, before, color, target, meta, time.time() + .3), daemon=True)
                    th.start()
                    self.verifiers = [t for t in self.verifiers if t.is_alive()] + [th]
                    if nxt is not None:
                        self.rec.start()
                        self._cs("cycles")

            if nxt is not None:
                plan, chosen, approached = nxt["plan"], nxt["chosen"], True
                self._log_plan(plan)
                self.plan, self.selected = plan, (chosen["x"], chosen["y"])
                tail = self._approach_wps(plan)
            else:
                plan, approached = None, False
                tail = [self._rest_wp()]
            self._leave_plate(drop, target, tail, on_left=left_plate)
            self.stats["placed"] += 1
            self.log.event("cycle_end", placed=self.stats["placed"], next_ready=nxt is not None)
            self.log.flush()
        msg = self.msg
        self._rest()
        self.phase = "idle"
        self.msg = ("data collection stopped" if collect else "auto stopped") if self.auto_stop.is_set() else msg

    def job_collect(self):
        self._cycles(collect=True)

    def job_auto(self):
        self._cycles(collect=False)

    def _start_episode(self):
        self.rec.start()
        self._cs("cycles")

    def _start_converter(self, name=None):
        """Importer of one dataset (default: the selected one); each dataset gets its own --watch process."""
        name = name or self.config["dataset"]
        proc = self.converters.get(name)
        if proc is not None and proc.poll() is None:
            return
        log = open(HERE / "to_lerobot.log", "a")
        self.converters[name] = subprocess.Popen(
            ["nice", "-n", "15", str(LEROBOT_PY), str(HERE / "to_lerobot.py"), "--recordings", str(REC_DIR),
             "--out", str(DATASET_DIR / name), "--repo-id", f"local/{name}", "--views", ",".join(self.views), "--watch"],
            stdout=log, stderr=subprocess.STDOUT, cwd=HERE)

    def _check_dataset(self, name, views=None):
        """Valid dataset name whose existing dataset (if any) has exactly the recorded camera streams."""
        name = str(name).strip()
        if not DATASET_NAME.match(name):
            raise ValueError("dataset name: letters, digits, '_', '-', '.' only")
        info = DATASET_DIR / name / "meta" / "info.json"
        if (DATASET_DIR / name).exists() and not info.exists():
            raise ValueError(f"datasets/{name} exists but is not a LeRobot dataset")
        if info.exists():
            have = {k for k in json.loads(info.read_text())["features"] if k.startswith("observation.images.")}
            want = {recorder.LEROBOT_KEYS[v] for v in (views or self.views) if v}
            if have != want:
                raise ValueError(f"datasets/{name} has other cameras ({', '.join(sorted(have))})")
        return name

    def converter_state(self):
        proc = self.converters.get(self.config["dataset"])
        return None if proc is None else ("running" if proc.poll() is None else f"exited {proc.returncode}")

    def rec_counts(self):
        if time.time() - self._rec_counts_t > 2:
            self._rec_counts, self._rec_counts_t = self.rec.counts(), time.time()
        return self._rec_counts

    # ---------------------------------------------------------------- commands
    def command(self, cmd, body):
        if cmd == "stop":
            self.log.event("user_stop", what="STOP")
            self.stop.set()
            self.auto_stop.set()
            if not self.busy:
                with self.bus.lock:
                    if all(self.torque):
                        self._hold()
            return "stop"
        if cmd == "torque_off":
            self.log.event("user_stop", what="torque_off")
            self.stop.set()
            self.auto_stop.set()
            with self.bus.lock:
                self.bus.torque_off()
                self.torque = self.bus.torque_state()
            self.cmd, self.phase, self.msg = None, "idle", "torque off: the arm is free"
            return "torque off"
        if cmd == "auto_stop":
            self.log.event("user_stop", what="stop after this cycle")
            self.auto_stop.set()
            self.msg = "stopping after the current brick"
            return self.msg
        if cmd == "routing":
            color, dest = body["color"], body["dest"]
            if color not in vision.COLORS or dest not in DESTS:
                raise ValueError("bad routing")
            self.config["routing"][color] = dest
            self.save_config()
            return f"{color} -> {dest}"
        if cmd == "source_corners":
            uv = np.array(body["uv"], float)
            if uv.shape != (4, 2):
                raise ValueError("need 4 corners")
            self.config["source"] = rig.backproject(uv, rig.Z_TABLE)[:, :2].tolist()
            self.redetect_source = False
            self.save_config()
            side = np.linalg.norm(np.diff(np.vstack([self.config["source"], self.config["source"][:1]]), axis=0), axis=1)
            return f"source area set (sides {', '.join(f'{x*1000:.0f}' for x in side)} mm)"
        if cmd == "redetect_source":
            self.redetect_source = True
            return "re-detecting the source area (clear its edges of bricks)"
        if cmd == "threshold":
            self.detector.threshold = float(np.clip(float(body["t"]), .05, .95))
            self.config["det_threshold"] = self.detector.threshold
            self.save_config()
            return f"detection threshold {self.detector.threshold:.2f}"
        if cmd == "dwell":
            self.config["dwell_s"] = float(np.clip(float(body["s"]), 0, 30))
            self.save_config()
            return f"dwell {self.config['dwell_s']} s"
        if cmd == "dataset":
            name = self._check_dataset(body["name"])
            if self.collect and self.busy:
                raise ValueError("stop the data collection before switching the dataset")
            self.config["dataset"] = self.rec.dataset = name
            self.save_config()
            self._rec_counts_t = 0.0
            exists = (DATASET_DIR / name / "meta" / "info.json").exists()
            return f"dataset {name} ({'append' if exists else 'new'})"
        if self.busy:
            raise ValueError("busy - press STOP first")
        if cmd == "hold":
            with self.bus.lock:
                self.bus.torque_on()
                self.torque = self.bus.torque_state()
            self.msg = "torque on: holding the current pose"
        elif cmd in ("record_inspect", "record_rest"):
            key = cmd.split("_")[1]
            self.poses[key] = self.readings.round(2).tolist()
            POSES.write_text(json.dumps(self.poses, indent=1))
            tip = self.model.tip(self.readings)
            self.msg = f"{key} pose recorded (tip at {np.round(tip * 1000).astype(int).tolist()} mm)"
        elif cmd == "select":
            if "index" in body:
                d = self.dets[int(body["index"])]
            else:
                u, v = float(body["u"]), float(body["v"])
                hit = [d for d in self.dets if d["mask"][min(int(v), 479), min(int(u), 639)]]
                d = hit[0] if hit else min(self.dets, key=lambda d: np.hypot(d["uv"][0] - u, d["uv"][1] - v), default=None)
                if d is None or np.hypot(d["uv"][0] - u, d["uv"][1] - v) > 60:
                    raise ValueError("no brick there")
            self.selected, self.plan = (d["x"], d["y"]), None
            self.msg = f"selected {d['color']} brick at x {d['x']*1000:.0f} y {d['y']*1000:.0f} mm -> {self.dest(d['color'])}"
        elif cmd == "plan":
            d = self.selected_det()
            if d is None:
                raise ValueError("select a brick first (click it in the image)")
            self.plan = self.plan_for(d)
            p = self.plan
            self.msg = f"plan ok: jaw {p['jaw_deg']:.0f} deg, tilt {p['rot_err_deg']:.1f} deg" + (" | " + "; ".join(p["warnings"]) if p["warnings"] else "")
        elif cmd == "pick":
            if self.plan is None:
                raise ValueError("plan first")
            self.run("picking", self.job_pick)
        elif cmd == "place":
            self.run("placing", self.job_place)
        elif cmd == "put_back":
            self.run("putting back", lambda: self.job_place("back"))
        elif cmd == "rest":
            self.run("resting", self._rest)
        elif cmd == "open":
            self.run("gripper", lambda: self._move(np.r_[self.cmd[:5], GRIP_OPEN], check_z=False))
        elif cmd == "close":
            self.run("gripper", lambda: self._move(np.r_[self.cmd[:5], GRIP_CLOSE], check_z=False))
        elif cmd == "collect":
            if self.holding is not None:
                raise ValueError("place the held brick first")
            self.auto_stop.clear()
            self.cstats = {"cycles": 0, "pick_eps": 0, "place_eps": 0, "discarded": 0, "unverified": 0, "plates": {}}
            self.collect = True
            self.run("collecting", self.job_collect)
        elif cmd == "auto":
            if self.holding is not None:
                raise ValueError("place the held brick first")
            self.auto_stop.clear()
            self.stats = {"placed": 0, "missed": 0, "skipped": 0}
            self.auto = True
            self.run("auto", self.job_auto)
        else:
            raise ValueError(f"unknown command {cmd}")
        return self.msg

    def state(self):
        tip = self.model.tip(self.readings)
        sel = self.selected_det()
        plan = None
        if self.plan:
            plan = {k: self.plan[k] for k in ("jaw_deg", "rot_err_deg", "approach_tilt_deg", "pos_err_mm", "neighbour_risk", "min_link_z_mm", "warnings")}
            plan["brick"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.plan["brick"].items()}
        plates = {k: {"x_mm": round(v["xy"][0] * 1000), "y_mm": round(v["xy"][1] * 1000), "r_mm": round(v["r"] * 1000)}
                  for k, v in self.config["plates"].items()}
        return {"phase": self.phase, "msg": self.msg, "busy": self.busy, "auto": self.auto, "torque": self.torque,
                "readings": np.round(self.readings, 1).tolist(), "names": rig.NAMES, "tip_mm": np.round(tip * 1000, 1).tolist(),
                "dets": [{"conf": round(d["conf"], 2), "x_mm": round(d["x"] * 1000), "y_mm": round(d["y"] * 1000),
                          "yaw_deg": round(np.degrees(d["yaw"]), 1), "iou": round(d["iou"], 2), "selected": d is sel,
                          "color": d["color"], "in_source": d["in_source"], "dest": self.dest(d["color"])} for d in self.dets],
                "det_ms": round(self.det_dt * 1000), "plan": plan,
                "holding": self.holding["color"] if self.holding else None,
                "poses": self.poses, "routing": self.config["routing"], "dwell_s": self.config["dwell_s"], "threshold": self.detector.threshold,
                "colors": vision.COLORS, "dests": DESTS, "plates": plates, "source_found": bool(self.config.get("source")),
                "stats": self.stats, "collect": self.collect, "cstats": self.cstats, "recording": self.rec.active is not None,
                "rec": self.rec_counts(), "dataset": self.config["dataset"], "dataset_path": str(DATASET_DIR / self.config["dataset"]),
                "datasets": sorted(p.parent.parent.name for p in DATASET_DIR.glob("*/meta/info.json")),
                "converter": self.converter_state(),
                "cams": self.rec.cameras_ok(2.0), "log_dir": str(self.log.dir) if self.log.dir else None}


APP: App = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/state":
            self._json(APP.state())
        elif self.path.startswith("/stream.mjpg"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                last = None
                while True:
                    j = APP.jpeg
                    if j is not None and j is not last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                        last = j
                    time.sleep(1 / 20)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.path.startswith("/api/"):
            return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            self._json({"ok": True, "msg": APP.command(self.path[5:], body)})
        except Exception as e:
            self._json({"ok": False, "msg": str(e)}, 400)


def main():
    global APP
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082089-if00",
                    help="follower serial port (by-id path survives re-plugging; ttyACM numbers can swap)")
    ap.add_argument("--top", default="serial:344223023634", help="context D415, USB serial (camera SN 243622061066) (index, /dev path or serial:<usb serial>)")
    ap.add_argument("--inspect", default="serial:344223023487", help="inspect D415, USB serial (camera SN 243622061531)")
    ap.add_argument("--wrist", default="serial:SN0001", help="wrist Innomaker U20CAM")
    ap.add_argument("--views", default="top,wrist", help="recorded camera streams (inspect camera dropped 2026-12-05)")
    ap.add_argument("--dataset", default=None, help="dataset name under datasets/ (default: the one last set in the UI)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--http", type=int, default=8090)
    a = ap.parse_args()
    APP = App(a)
    for name in recorder.pending(REC_DIR):                  # import episodes left from an earlier run
        APP._start_converter(name)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))   # run the cleanup below on kill
    srv = ThreadingHTTPServer((a.host, a.http), Handler)
    srv.daemon_threads = True
    print(f"open http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.http}", flush=True)
    try:
        srv.serve_forever()
    finally:
        for proc in APP.converters.values():
            if proc.poll() is None:
                proc.terminate()                            # finishes the current episode and finalizes
        APP.bus.close()


if __name__ == "__main__":
    main()
