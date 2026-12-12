"""Grasp / drop IK as pure functions, run in worker processes (pick_server's process pool) so that planning neither
blocks nor jitters the 50 Hz control loop. One task per jaw candidate of a brick, so candidates and bricks run in
parallel.
"""
import os
import threading
import time

import numpy as np

import rig

GRASP_Z = .015                # gripper point (object centre between the jaws) above the table at the grasp
HOVER_DZ = .10
CLEAR = .005                  # brick face kept this far from the fixed jaw on the way down
DROP_Z, DROP_HOVER_Z = .065, .115   # gripper point above the table when releasing over a plate / approaching it
DESCENT_DZ = (0, .007, .015, .025, .04, .06, .08, HOVER_DZ)

_MODELS = {}


def init_worker():
    try:
        os.nice(5)                                  # the control loop and the detector come first
    except OSError:
        pass
    parent = os.getppid()

    def watch():                                    # the pool's queues keep idle workers alive: leave with the server
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def _model(cal):
    key = repr(cal)
    if key not in _MODELS:
        _MODELS[key] = rig.JointModel(cal)
    return _MODELS[key]


def warmup(_=None):
    return os.getpid()


def jaw_candidates(d):
    width_axis = d["yaw"] + np.pi / 2 if d["L"] > d["W"] else d["yaw"]
    if d["L"] == d["W"]:
        return [width_axis + k * np.pi / 2 for k in range(4)]
    return [width_axis + k * np.pi for k in range(2)]


def grasp_candidate(cal, d, others, a, r_ref):
    """Top-down grasp of brick d (x, y, yaw, L, W) with the jaws closing along angle a, plus the vertical path
    hover -> grasp. others: xy of the other bricks (neighbour risk). r_ref: readings the arm will start from.
    Returns a result dict or None (unreachable / path not smooth)."""
    model = _model(cal)
    c = np.array([d["x"], d["y"]])
    lo, hi = model.q_bounds()
    rng = np.random.default_rng(0)
    seeds = [model.q(np.zeros(6)), model.q(r_ref)] + [lo + (hi - lo) * rng.random(5) for _ in range(10)]
    pt = np.array([rig.FIXED_FACE_X + d["W"] / 2 + CLEAR, rig.GP[1], rig.GP[2]])
    R = rig.topdown(a)
    ax = np.array([np.cos(a), np.sin(a)])
    risk = 0.0          # neighbours in the jaw sweep: fixed jaw on -ax side, open moving jaw up to ~45 mm on +ax side
    for o in others:
        rel = np.asarray(o) - c
        along, perp = rel @ ax, abs(rel[0] * ax[1] - rel[1] * ax[0])
        if perp < d["W"] / 2 + .03 and -(d["W"] / 2 + .035) < along < d["W"] / 2 + .06:
            risk += 1.0 / max(np.hypot(*rel), .02)
    q_g, pe, re = rig.ik(model, np.r_[c, rig.Z_TABLE + GRASP_Z], R, model.q(np.zeros(6)), pt=pt, seeds=seeds)
    if pe > .002:
        return None
    path, guess, worst_rot, worst_pos, grasp_rot = [], q_g, re, pe, re
    for dz in DESCENT_DZ:
        target = np.r_[c, rig.Z_TABLE + GRASP_Z + dz]
        q, pe2, re2 = rig.ik(model, target, R, guess, pt=pt)
        guess = q
        worst_rot, worst_pos = max(worst_rot, re2), max(worst_pos, pe2)
        path.append({"q": q, "dz": dz, "gp_base": target.tolist()})
    path = path[::-1]                                        # hover -> grasp
    jumps = max(np.abs(np.diff([p["q"] for p in path], axis=0)).max(axis=0))
    if worst_pos > .002 or jumps > np.radians(25):
        return None
    minz = min(rig.link_points(p["q"])[:, 2].min() for p in path) - rig.Z_TABLE
    roll_move = abs(model.r(path[0]["q"])[4] - np.asarray(r_ref)[4])
    score = grasp_rot + .2 * worst_rot + 40 * risk + .05 * roll_move
    for p in path:
        p["r"] = model.r(p["q"]).round(2).tolist()
        p["q"] = p["q"].tolist()
    return dict(jaw_deg=float(np.degrees(a)), rot_err_deg=float(grasp_rot), approach_tilt_deg=float(worst_rot),
                pos_err_mm=float(worst_pos * 1000), neighbour_risk=float(risk), score=float(score),
                min_link_z_mm=float(minz * 1000), descent=path,
                jaw_segment=[(np.r_[c - ax * (d["W"] / 2 + .01), rig.Z_TABLE + .012]).tolist(),
                             (np.r_[c + ax * (d["W"] / 2 + .03), rig.Z_TABLE + .012]).tolist()])


def drop_plan(cal, plate, p, inspect_r):
    """Release pose over a plate: centre if reachable nearly vertical, else moved toward the robot."""
    model = _model(cal)
    c, r = np.array(p["xy"]), p["r"]
    radial = -c / np.linalg.norm(c)
    guess = model.q(inspect_r)
    lo, hi = model.q_bounds()
    rng = np.random.default_rng(1)
    seeds = [lo + (hi - lo) * rng.random(5) for _ in range(6)]
    best = None
    for inset in np.arange(0, max(r - .045, 0) + 1e-9, .015):
        xy = c + radial * inset
        yaw = np.arctan2(xy[1], xy[0])
        q_d, pe, re = rig.ik(model, np.r_[xy, rig.Z_TABLE + DROP_Z], rig.topdown(yaw), guess, seeds=seeds, w_rot=.3)
        q_h, pe2, re2 = rig.ik(model, np.r_[xy, rig.Z_TABLE + DROP_HOVER_Z], rig.topdown(yaw), q_d, w_rot=.3)
        if max(pe, pe2) > .003:
            continue
        cand = (max(re, re2), inset, q_d, q_h, xy)
        if best is None or cand[0] < best[0]:
            best = cand
        if cand[0] < 20:
            break
    if best is None:
        raise ValueError(f"{plate} plate is out of reach")
    tilt, inset, q_d, q_h, xy = best
    return {"plate": plate, "xy": xy.tolist(), "inset_mm": round(inset * 1000), "tilt_deg": round(tilt, 1),
            "drop_r": model.r(q_d).round(2).tolist(), "hover_r": model.r(q_h).round(2).tolist()}
