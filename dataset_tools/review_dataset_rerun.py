"""Review a local LeRobot v3.0 dataset in Rerun: camera videos + joint state/action + task per episode.

    python dataset_tools/review_dataset_rerun.py pick/datasets/so101_pick_real_2cam
    python dataset_tools/review_dataset_rerun.py pick/datasets/so101_pick_real_2cam --episodes 0 5 7
    python dataset_tools/review_dataset_rerun.py pick/datasets/so101_pick_real_2cam --save review.rrd

The videos are not decoded here: each mp4 is logged once as a video asset and every frame references it
by timestamp, so even the whole dataset loads in seconds. Timelines:
  index         global frame index (scrub through all selected episodes back to back)
  frame_index   frame within the episode
  time          seconds within the episode
Each episode start logs a text entry with its task, so the "task" log doubles as an episode list.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb


def read_parquets(folder):
    return pd.concat([pd.read_parquet(f) for f in sorted(Path(folder).glob("*/*.parquet"))], ignore_index=True)


def short(key):
    return key.removeprefix("observation.images.").split()[0]          # "observation.images.top camera" -> "top"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="default: all")
    ap.add_argument("--save", type=Path, default=None, help="write an .rrd file instead of opening the viewer")
    args = ap.parse_args()
    root = args.dataset.resolve()
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = info["fps"]
    video_keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    vec_keys = [k for k, f in info["features"].items() if f["dtype"] == "float32" and len(f["shape"]) == 1 and f["shape"][0] > 1]
    episodes = read_parquets(root / "meta" / "episodes").sort_values("episode_index")
    if args.episodes is not None:
        episodes = episodes[episodes.episode_index.isin(args.episodes)]
    data = read_parquets(root / "data")
    data = data[data.episode_index.isin(episodes.episode_index)].sort_values("index")
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    task_name = {int(r.task_index): t for t, r in tasks.iterrows()}

    rr.init(f"lerobot_review_{root.name}")
    if args.save:
        rr.save(args.save)
    else:
        rr.spawn()

    joints = info["features"]["observation.state"]["names"] if "observation.state" in info["features"] else None
    plots = [rrb.TimeSeriesView(origin=f"joints/{j.removesuffix('.pos')}", name=j.removesuffix(".pos"))
             for j in (joints or [])]
    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(*[rrb.Spatial2DView(origin=f"cameras/{short(k)}", name=short(k)) for k in video_keys],
                         rrb.TextLogView(origin="task", name="episodes / tasks")),
            rrb.Grid(*plots, grid_columns=2),
            column_shares=[2, 3]),
        rrb.TimePanel(timeline="index"), collapse_panels=True))

    # --- videos: one asset per mp4 file, frames referenced by timestamp
    for key in video_keys:
        files = episodes[[f"videos/{key}/chunk_index", f"videos/{key}/file_index"]].drop_duplicates()
        for chunk, file in files.itertuples(index=False):
            path = root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            rr.log(f"videos/{short(key)}/chunk{chunk:03d}_file{file:03d}", rr.AssetVideo(path=path), static=True)

    for _, ep in episodes.iterrows():
        rows = data[data.episode_index == ep["episode_index"]]
        idx = rows["index"].to_numpy()
        fidx = rows["frame_index"].to_numpy()
        ts = rows["timestamp"].to_numpy()
        times = [rr.TimeColumn("index", sequence=idx), rr.TimeColumn("frame_index", sequence=fidx),
                 rr.TimeColumn("time", duration=ts)]
        rr.set_time("index", sequence=int(idx[0]))
        rr.set_time("frame_index", sequence=0)
        rr.set_time("time", duration=0.0)
        task = task_name.get(int(rows["task_index"].iloc[0]), "?")
        rr.log("task", rr.TextLog(f"episode {ep['episode_index']}: {task}  ({len(rows)} frames, {len(rows) / fps:.1f} s)"))
        for key in video_keys:
            chunk, file = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
            start = float(ep[f"videos/{key}/from_timestamp"])
            rr.send_columns(f"cameras/{short(key)}", indexes=times, columns=rr.VideoFrameReference.columns(
                timestamp=np.round((start + ts) * 1e9).astype(np.int64),                 # nanoseconds
                video_reference=[f"videos/{short(key)}/chunk{chunk:03d}_file{file:03d}"] * len(ts)))
        for key in vec_keys:
            values = np.stack(rows[key].to_numpy())
            names = info["features"][key].get("names") or [str(i) for i in range(values.shape[1])]
            for i, name in enumerate(names):
                rr.send_columns(f"joints/{name.removesuffix('.pos')}/{key.split('.')[-1]}", indexes=times,
                                columns=rr.Scalars.columns(scalars=values[:, i]))
    print(f"logged {len(episodes)} episodes, {len(data)} frames of {root}" + (f" -> {args.save}" if args.save else ""))


if __name__ == "__main__":
    main()
