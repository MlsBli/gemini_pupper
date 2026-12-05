"""Phase 4 results: the zero-shot table, precision on the tracked motions, and a figure.

New in Phase 4. Input: the rows run_many (track.py) returns, one per motion and
driver: "plain", "specialist", and one label per general tracker (e.g. "pgt_v1@5000"),
each with the reference's test set (4a/4b/4c).
"""
import statistics
from pathlib import Path

from .metrics import SPECS
from .track import load_tracked

SET_NAMES = {"4a": "benchmark requests", "4b": "new requests", "4c": "held-out course tricks"}


def drivers(rows: list[dict]) -> list[str]:
  """The drivers in the rows: plain replay first, then the trackers, then the specialists."""
  labels = {r["label"] for r in rows}
  return ["plain"] * ("plain" in labels) + sorted(labels - {"plain", "specialist"}) + ["specialist"] * ("specialist" in labels)


def table(rows: list[dict]) -> list[dict]:
  """Per test set and driver: how many motions stay up (not FALLS), how many HOLD UP,
  and the median worst errors."""
  out = []
  for s in sorted({r["set"] for r in rows}):
    for label in drivers(rows):
      rs = [r for r in rows if r["set"] == s and r["label"] == label and r.get("verdict")]
      if not rs:
        continue
      out.append(dict(
        set=s, name=SET_NAMES.get(s, s), driver=label, n=len(rs),
        stays_up=sum(r["verdict"] != "FALLS" for r in rs), holds_up=sum(r["verdict"] == "HOLDS UP" for r in rs),
        median_cm=round(statistics.median(r["pos_cm"] for r in rs), 1),
        median_deg=round(statistics.median(r["tilt_deg"] for r in rs), 1),
        median_joint_rad=round(statistics.median(r["joint_rms_rad"] for r in rs), 3),
      ))
  return out


def precision(rows: list[dict], ts, results_dir, label: str = "v1") -> list[dict]:
  """For the benchmark's precise requests: the check on the reference, and the same check
  on what the robot actually did under `label` (does tracking keep the numbers?).
  ts: the TestSet (testset.py); results_dir: where run_many wrote the results."""
  from .dataset import motion_from_npz

  by_id = {r["id"]: r for r in ts.rows()}
  out = []
  for r in rows:
    t = by_id.get(r["id"], {})
    if r["label"] != label or not t.get("spec") or not r.get("verdict"):
      continue
    name, kw = t["spec"]
    ref = SPECS[name](motion_from_npz(ts.motions / f"{r['id']}.npz"), **kw)
    got = SPECS[name](load_tracked(Path(results_dir) / f"{r['id']}__{label}.json"), **kw)
    out.append(dict(id=r["id"], check=name, reference_ok=ref["ok"], reference=ref["measured"],
                    tracked_ok=got["ok"], tracked=got["measured"]))
  return out


def foot_tracking(rows: list[dict], ts, results_dir, label: str = "v1", min_lift_cm: float = 2.0) -> list[dict]:
  """How much of each paw lift the robot actually does (the verdicts only see the torso).

  For every motion whose reference lifts a foot at least min_lift_cm: the foot with
  the biggest lift, its peak height in the reference and in the recorded trajectory,
  and their ratio (1 = the lift is done in full, 0 = the paw stays on the ground).
  """
  import numpy as np

  from mjlab.tasks.tracking.config.pupper import motion_design as md

  from .dataset import motion_from_npz
  from .motion import LEGS, feet_series

  out = []
  for r in rows:
    if r["label"] != label or not r.get("verdict"):
      continue
    ref = feet_series(motion_from_npz(ts.motions / f"{r['id']}.npz"))[..., 2] - md.FOOT_RADIUS
    k = int(np.argmax(ref.max(0)))
    if 100 * ref[:, k].max() < min_lift_cm:
      continue
    got = feet_series(load_tracked(Path(results_dir) / f"{r['id']}__{label}.json"))[..., 2] - md.FOOT_RADIUS
    n = min(len(ref), len(got))
    out.append(dict(id=r["id"], set=r["set"], foot=LEGS[k], reference_cm=round(100 * float(ref[:n, k].max()), 1),
                    tracked_cm=round(100 * float(got[:n, k].max()), 1),
                    ratio=round(float(got[:n, k].max() / ref[:n, k].max()), 2), verdict=r["verdict"]))
  return out


def travel_tracking(rows: list[dict], ts, results_dir, label: str, min_travel_m: float = 0.1,
                    min_turn_deg: float = 20.0) -> list[dict]:
  """For motions that walk somewhere (v3): how far and which way the reference goes,
  against what the robot actually did. Both start at the same pose, so their paths
  can be compared directly: distance (and its ratio), final heading, and how far the
  robot's path strays from the reference's at worst."""
  import numpy as np

  from .dataset import motion_from_npz
  from .script import travel

  out = []
  for r in rows:
    if r["label"] != label or not r.get("verdict"):
      continue
    ref = motion_from_npz(ts.motions / f"{r['id']}.npz")
    want = travel(ref)
    if want["distance_m"] < min_travel_m and abs(want["heading_deg"]) < min_turn_deg:
      continue
    got_m = load_tracked(Path(results_dir) / f"{r['id']}__{label}.json")
    got = travel(got_m)
    n = min(len(ref.root_pos), len(got_m.root_pos))
    stray = float(np.linalg.norm(ref.root_pos[:n, :2] - got_m.root_pos[:n, :2], axis=1).max())
    out.append(dict(id=r["id"], set=r["set"], verdict=r["verdict"], asked_m=want["distance_m"], done_m=got["distance_m"],
                    ratio=round(got["distance_m"] / want["distance_m"], 2) if want["distance_m"] >= min_travel_m else None,
                    asked_turn_deg=want["heading_deg"], done_turn_deg=got["heading_deg"],
                    heading_error_deg=round(abs((got["heading_deg"] - want["heading_deg"] + 180) % 360 - 180), 1),
                    worst_stray_cm=round(100 * stray, 1)))
  return out


def figure(rows: list[dict], png, tracker: str | None = None) -> None:
  """Left: share of motions that HOLD UP, per test set and driver. Right: each motion's
  worst tilt, plain replay vs `tracker` (default: the last tracker; below the diagonal =
  the tracker follows it better)."""
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  t = table(rows)
  sets = sorted({r["set"] for r in t})
  ds = drivers(rows)
  tracker = tracker or ([d for d in ds if d not in ("plain", "specialist")] or ["v1"])[-1]
  fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
  w = 0.8 / len(ds)
  for i, d in enumerate(ds):
    xs, ys, ns = [], [], []
    for j, s in enumerate(sets):
      r = next((r for r in t if r["set"] == s and r["driver"] == d), None)
      if r:
        xs.append(j + i * w)
        ys.append(100 * r["holds_up"] / r["n"])
        ns.append(r["n"])
    bars = a.bar(xs, ys, w, label=d)
    for bar, n in zip(bars, ns):
      a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"n={n}", ha="center", fontsize=8)
  a.set_xticks([j + w * (len(ds) - 1) / 2 for j in range(len(sets))])
  a.set_xticklabels([f"{s}\n{SET_NAMES.get(s, s)}" for s in sets])
  a.set_ylabel("% of motions that HOLD UP")
  a.set_ylim(0, 110)
  a.legend()
  plain = {r["id"]: r for r in rows if r["label"] == "plain" and r.get("verdict")}
  all_pts = []
  for s in sets:
    pts = [(plain[r["id"]]["tilt_deg"], r["tilt_deg"]) for r in rows
           if r["label"] == tracker and r["set"] == s and r.get("verdict") and r["id"] in plain]
    if pts:
      b.scatter(*zip(*pts), label=SET_NAMES.get(s, s), alpha=0.75)
      all_pts += pts
  lim = max([max(p) for p in all_pts] + [10]) * 1.1
  b.set_xlim(0, lim)
  b.set_ylim(0, lim)
  b.plot([0, lim], [0, lim], "k--", lw=0.8)
  b.axhline(10, color="grey", lw=0.6, ls=":")
  b.set_xlabel("worst tilt, plain replay (deg)")
  b.set_ylabel(f"worst tilt, {tracker} zero-shot (deg)")
  b.set_xscale("symlog", linthresh=10)
  b.set_yscale("symlog", linthresh=10)
  b.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(png, dpi=100)
  plt.close(fig)
