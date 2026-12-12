"""Append recorded episodes (pick_server data collection) to a LeRobot v3.0 dataset with test_dataset's features.

    pick/.venv-lerobot/bin/python pick/to_lerobot.py --recordings pick/recordings --out pick/datasets/so101_pick_real_2cam [--views top,wrist] [--watch]

Imports every recordings/*/ep_*/ whose "ready" marker names this dataset (the folder name of --out; an empty marker
means recorder.LEGACY_DATASET) and that has no "imported.<dataset name>" marker, in order, then finalizes the dataset
(valid on disk after every batch). --watch keeps polling; SIGTERM finishes the current batch and exits.
A line per imported episode goes to <out>/meta/collection_log.jsonl (source dir, task, verification meta).
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import recorder

HERE = Path(__file__).resolve().parent
VIEWS = recorder.LEROBOT_KEYS
STOP = False


def on_term(*_):
    global STOP
    STOP = True


def marker(out):
    return f"imported.{Path(out).name}"


def pending(rec, out):
    return recorder.pending(rec, Path(out).name)


def open_dataset(args, info):
    out = Path(args.out)
    if (out / "meta" / "info.json").exists():
        return LeRobotDataset.resume(args.repo_id, root=out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists but is not a LeRobot dataset")
    keep = {VIEWS[v] for v in args.views}
    features = {k: {a: b for a, b in f.items() if a != "info"} for k, f in info["features"].items()
                if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")
                and (not k.startswith("observation.images.") or k in keep)}
    return LeRobotDataset.create(args.repo_id, fps=info["fps"], features=features, root=out,
                                 robot_type=info["robot_type"], use_videos=True)


def import_episode(ds, ep_dir, views):
    meta = json.loads((ep_dir / "episode.json").read_text())
    data = np.load(ep_dir / "data.npz")
    caps = {VIEWS[v]: cv2.VideoCapture(str(ep_dir / f"{v}.avi")) for v in views}
    n = len(data["state"])
    written = 0
    for i in range(n):
        frame = {"action": data["action"][i].astype(np.float32), "observation.state": data["state"][i].astype(np.float32),
                 "task": meta["task"]}
        ok_all = True
        for k, c in caps.items():
            ok, img = c.read()
            if not ok:
                ok_all = False
                break
            frame[k] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if not ok_all:
            break
        ds.add_frame(frame)
        written += 1
    for c in caps.values():
        c.release()
    ds.save_episode()
    return meta, written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", default=str(HERE / "recordings"))
    ap.add_argument("--out", default=str(HERE / "datasets" / "so101_pick_real_2cam"))
    ap.add_argument("--repo-id", default="local/so101_pick_real_2cam")
    ap.add_argument("--info", default=str(HERE / "real_info.json"))
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--views", default="top,wrist", help="camera streams to include (top, inspect, wrist)")
    args = ap.parse_args()
    args.views = [v for v in args.views.split(",") if v]
    signal.signal(signal.SIGTERM, on_term)
    info = json.loads(Path(args.info).read_text())
    rec = Path(args.recordings)
    log = Path(args.out) / "meta" / "collection_log.jsonl"
    parent = os.getppid()
    while not STOP:
        if args.watch and os.getppid() != parent:          # the server died: finish here, never outlive it
            break
        todo = pending(rec, args.out)
        if todo:
            ds = open_dataset(args, info)
            try:
                for ep_dir in todo:
                    if STOP:
                        break
                    meta, n = import_episode(ds, ep_dir, args.views)
                    idx = ds.meta.total_episodes - 1
                    (ep_dir / marker(args.out)).write_text(json.dumps({"episode_index": idx, "frames": n}))
                    with open(log, "a") as f:
                        f.write(json.dumps({"episode_index": idx, "source": str(ep_dir), "frames": n,
                                            "task": meta["task"], "meta": meta.get("meta", {})}) + "\n")
                    print(f"episode {idx}: {n} frames '{meta['task']}' <- {ep_dir}", flush=True)
            finally:
                ds.finalize()
        elif not args.watch:
            break
        else:
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
