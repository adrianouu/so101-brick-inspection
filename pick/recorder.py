"""Episode recorder for data collection: 30 Hz robot state / commanded action + three camera streams.

Each episode is staged as recordings/<session>/ep_XXXX/ with top.avi, inspect.avi, wrist.avi (MJPG), data.npz
(state, action, t) and episode.json (task, meta, dataset). A "ready" marker holding the target dataset name is written
when the episode is committed (the dataset selected when the episode started); to_lerobot.py appends the ready episodes
of its dataset and writes an "imported.<dataset name>" marker. Older episodes have an empty "ready" file: they belong
to LEGACY_DATASET.
Recorded views are configurable (the inspect camera is not recorded since 2026-12-05).
"""
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FPS = 30
VIEWS = ("top", "inspect", "wrist")
LEROBOT_KEYS = {"top": "observation.images.top camera", "inspect": "observation.images.inspect cam",
                "wrist": "observation.images.wrist cam"}
LEGACY_DATASET = "so101_pick_real_2cam"          # target of the episodes recorded before datasets were selectable


def target_dataset(ready_file):
    """Dataset an episode was recorded for (the content of its "ready" marker)."""
    return Path(ready_file).read_text().strip() or LEGACY_DATASET


def pending(root, dataset=None):
    """Committed episode dirs not yet imported into their dataset: {dataset name: [dirs]} (or the dirs of one dataset)."""
    out = {}
    for p in sorted(Path(root).glob("*/ep_*/ready")):
        name = target_dataset(p)
        if not (p.parent / f"imported.{name}").exists():
            out.setdefault(name, []).append(p.parent)
    return out if dataset is None else out.get(dataset, [])


class Recorder:
    def __init__(self, root, cams, get_state, views=("top", "wrist"), dataset=LEGACY_DATASET):
        self.root = Path(root)
        self.views = tuple(views)               # recorded camera streams
        self.dataset = dataset                  # target dataset name of episodes started from now on
        self.cams = cams                    # view -> vision.Camera
        self.get_state = get_state          # () -> (state[6], action[6]) in LeRobot readings
        self.session = None
        self.active = None

    def _next_dir(self):
        if self.session is None:
            self.session = self.root / time.strftime("%Y%m%d_%H%M%S")
        self.session.mkdir(parents=True, exist_ok=True)
        idx = len(list(self.session.glob("ep_*")))
        d = self.session / f"ep_{idx:04d}"
        d.mkdir()
        return d

    def cameras_ok(self, max_age=1.0):
        now = time.time()
        return {v: (self.cams[v].latest()[1] > now - max_age) for v in self.views}

    def start(self):
        if self.active is not None:
            self.cut()
        d = self._next_dir()
        writers = {}
        for v in self.views:
            w = cv2.VideoWriter(str(d / f"{v}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (640, 480))
            w.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
            writers[v] = w
        ep = {"dir": d, "writers": writers, "state": [], "action": [], "t": [], "stop": threading.Event(),
              "started": time.time(), "max_age": {v: 0.0 for v in self.views}, "dataset": self.dataset}
        ep["thread"] = threading.Thread(target=self._loop, args=(ep,), daemon=True)
        ep["thread"].start()
        self.active = ep
        return ep

    def _loop(self, ep):
        t0, k = time.time(), 0
        blank = np.zeros((480, 640, 3), np.uint8)
        while not ep["stop"].is_set():
            now = time.time()
            for v in self.views:
                f, stamp = self.cams[v].latest()
                ep["max_age"][v] = max(ep["max_age"][v], now - stamp)      # camera stalled / unplugged?
                ep["writers"][v].write(blank if f is None else f)
            s, a = self.get_state()
            ep["state"].append(np.asarray(s, np.float32))
            ep["action"].append(np.asarray(a, np.float32))
            ep["t"].append(time.time() - t0)
            k += 1
            wait = t0 + k / FPS - time.time()
            if wait > 0:
                time.sleep(wait)

    def cut(self):
        """Stop capturing; the episode stays pending until commit() or discard()."""
        ep, self.active = self.active, None
        if ep is None:
            return None
        ep["stop"].set()
        ep["thread"].join()
        for w in ep["writers"].values():
            w.release()
        return ep

    def stalled(self, ep, limit=1.0):
        """Cameras whose frames were older than `limit` s at some point of the episode."""
        return [v for v, a in ep["max_age"].items() if a > limit]

    def commit(self, ep, task, meta=None):
        """Save the episode; returns the stalled cameras instead (and discards it) if any camera froze."""
        if ep is None:
            return []
        bad = self.stalled(ep)
        if bad:
            self.discard(ep, "camera stalled")
            return bad
        d = ep["dir"]
        np.savez(d / "data.npz", state=np.array(ep["state"]), action=np.array(ep["action"]), t=np.array(ep["t"]))
        (d / "episode.json").write_text(json.dumps({"task": task, "frames": len(ep["state"]), "fps": FPS, "views": list(self.views),
                                                    "started": ep["started"], "dataset": ep["dataset"], "meta": meta or {}},
                                                   indent=1))
        (d / "ready").write_text(ep["dataset"])
        return []

    def discard(self, ep, reason=""):
        if ep is not None:
            shutil.rmtree(ep["dir"], ignore_errors=True)

    def counts(self, dataset=None):
        """Committed / imported / pending episodes of a dataset (default: the selected one)."""
        name = dataset or self.dataset
        ready = [p for p in self.root.glob("*/ep_*/ready") if target_dataset(p) == name]
        imported = sum((p.parent / f"imported.{name}").exists() for p in ready)
        return {"committed": len(ready), "imported": imported, "pending": len(ready) - imported}
