"""Always-on execution log of every robot job (manual, auto, data collection), for trajectory analysis.

One directory per job: logs/<YYYYMMDD>/<HHMMSS>_<job>/
  events.jsonl      one JSON object per line: {"t": s since job start, "wall": unix time, "kind": ..., ...}
                    kinds: job_start, segment (start of every move / vertical path / settle, with its label,
                    planned duration and endpoints), plan, drop_plan, scene (detections), planning (compute time),
                    wait, grasp_check, missed, episode (commit / discard + task), user_stop, error, job_end
  samples_XXXX.npz  dense 50 Hz control-loop samples while the arm moves or settles (flushed per cycle):
                    data  float32 [N, len(columns)], columns  list of names:
                      t, seg, loop_ms, cmd_<joint> (commanded readings), pos_<joint> (measured readings),
                      spd_<joint> (servo speed, ticks/s), load_<joint> (servo load, 0.1 % of max torque)
Readings are LeRobot units (arm -100..100, gripper 0..100); 4096 ticks per turn.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COLUMNS = (["t", "seg", "loop_ms"] + [f"cmd_{j}" for j in JOINTS] + [f"pos_{j}" for j in JOINTS]
           + [f"spd_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS])


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.round(4).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class TrajLog:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.dir, self.f = None, None
        self.buf, self.part, self.seg, self.t0 = [], 0, -1, 0.0
        self.last_sample = None

    @property
    def active(self):
        return self.f is not None

    def start(self, job, **meta):
        with self.lock:
            if self.f is not None:
                self._close_locked("superseded")
            now = time.localtime()
            self.dir = self.root / time.strftime("%Y%m%d", now) / f"{time.strftime('%H%M%S', now)}_{job}"
            self.dir.mkdir(parents=True, exist_ok=True)
            self.f = open(self.dir / "events.jsonl", "a")
            self.buf, self.part, self.seg, self.t0, self.last_sample = [], 0, -1, time.time(), None
        self.event("job_start", job=job, **meta)

    def event(self, kind, **data):
        with self.lock:
            if self.f is None:
                return
            now = time.time()
            try:
                self.f.write(json.dumps({"t": round(now - self.t0, 4), "wall": round(now, 4), "kind": kind, **data},
                                        default=_jsonable) + "\n")
                self.f.flush()
            except Exception as e:                       # logging must never stop the robot
                print("trajlog event error:", e, flush=True)

    def segment(self, kind, label, **data):
        self.seg += 1
        self.event("segment", id=self.seg, type=kind, label=label, **data)

    def sample(self, cmd, pos, spd=None, load=None):
        if self.f is None:
            return
        now = time.time()
        loop_ms = 0.0 if self.last_sample is None else (now - self.last_sample) * 1000
        self.last_sample = now
        z = np.full(6, np.nan)
        row = np.concatenate([[now - self.t0, self.seg, loop_ms], np.asarray(cmd, float), np.asarray(pos, float),
                              z if spd is None else np.asarray(spd, float), z if load is None else np.asarray(load, float)])
        self.buf.append(row.astype(np.float32))

    def gap(self):
        """Mark a pause in sampling (planning / waiting) so loop_ms does not count it."""
        self.last_sample = None

    def flush(self):
        with self.lock:
            self._flush_locked()

    def _flush_locked(self):
        if self.dir is None or not self.buf:
            return
        try:
            np.savez_compressed(self.dir / f"samples_{self.part:04d}.npz", data=np.stack(self.buf), columns=np.array(COLUMNS))
            self.part += 1
            self.buf = []
        except Exception as e:
            print("trajlog flush error:", e, flush=True)

    def close(self, outcome, **data):
        self.event("job_end", outcome=outcome, **data)
        with self.lock:
            self._close_locked(None)

    def _close_locked(self, outcome):
        if outcome is not None and self.f is not None:
            self.f.write(json.dumps({"t": round(time.time() - self.t0, 4), "kind": "job_end", "outcome": outcome}) + "\n")
        self._flush_locked()
        if self.f is not None:
            self.f.close()
        self.f = None


def load(job_dir):
    """(events list, samples dict column -> array) of one logged job."""
    job_dir = Path(job_dir)
    events = [json.loads(l) for l in (job_dir / "events.jsonl").read_text().splitlines() if l.strip()]
    parts = sorted(job_dir.glob("samples_*.npz"))
    if not parts:
        return events, {}
    cols = list(np.load(parts[0])["columns"])
    data = np.concatenate([np.load(p)["data"] for p in parts])
    return events, {c: data[:, i] for i, c in enumerate(cols)}
