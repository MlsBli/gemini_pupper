"""Motion scripts: walking, gestures and pauses in one motion (v3).

New for v3. What Gemini writes for a request is now a script, a list of segments:

  {"plan": "...", "segments": [
     {"walk": {"forward": 0.1, "turn": 0, "duration": 3, "gait": "trot"},
      "style": {"body_dz": -0.03, "pitch": 5, "step_height": 0.03}},
     {"pose": [ keyframes in the usual format, from the stand back to the stand ]},
     {"pause": 0.5}
  ]}

  walk   gait.Walk: speed (m/s), sideways (m/s), turn (deg/s), duration (s), gait,
         and a style (body height and tilt, sway, bob, step height, cadence). Speeds
         are averages: distance = speed x duration, angle = turn x duration.
  pose   the existing keyframe format (keyframes.parse_keyframes, unchanged),
         played wherever Pupper is standing at that point, facing its way then.
  pause  stand still for that many seconds.

The old one-motion format, {"keyframes": [...]}, is a script with one pose
segment, and goes through exactly the old path (build_from_keyframes, finalize,
gate), so in-place requests behave as before.

compose() chains the segments, each starting where the last one stopped (all of
them start and end standing). gate_script() checks the result: the same
thresholds as verify.gate, except that static balance is only checked while
standing still (a trot is held up on two feet at a time, by design), and the
open-loop physics replay only decides for motions without walking. For walking,
the tracker's own simulation is the real check (the demo and the motion server
run it).
"""
import math

import numpy as np

from mjlab.tasks.tracking.config.pupper import motion_design as md

from . import gait
from .dataset import place
from .keyframes import build_from_keyframes, parse_keyframes, reach_problems
from .motion import FPS, concat_motions, quat_to_rpy
from .verify import GATE, _longest_run, contact_analysis, finalize, gate, physics_gate, slide_stats

MAX_SEGMENTS = 8
MAX_TOTAL_S = 20.0
WALK_KEYS = ("forward", "sideways", "turn", "duration", "gait")
STYLE_KEYS = ("body_dz", "pitch", "roll", "sway", "bob", "step_height", "cadence")
MAX_WALK_FOOT_ERROR_CM = 0.5  # IK must put every walking foot within this of its plan


def _num(v, what, errs, lo=None, hi=None):
  try:
    x = float(v)
  except (TypeError, ValueError):
    errs.append(f"{what} must be a number, got {v!r}")
    return None
  if not math.isfinite(x):
    errs.append(f"{what} must be finite")
    return None
  if lo is not None and not lo - 1e-9 <= x <= hi + 1e-9:
    errs.append(f"{what} must be in [{lo:g}, {hi:g}], got {x:g}")
  return x


def parse_script(obj) -> tuple[list[tuple], list[str]]:
  """Gemini's reply (a parsed JSON object) -> segments [("walk", gait.Walk) |
  ("pose", [KF]) | ("pause", seconds)], plus every problem found."""
  if isinstance(obj, dict) and "segments" not in obj and "keyframes" in obj:
    obj = {"segments": [{"pose": obj["keyframes"]}]}  # the old one-motion format
  segs = obj.get("segments") if isinstance(obj, dict) else None
  if not isinstance(segs, list) or not segs:
    return [], ['reply with {"plan": "...", "segments": [...]}: at least one segment']
  errs: list[str] = []
  if len(segs) > MAX_SEGMENTS:
    errs.append(f"at most {MAX_SEGMENTS} segments, got {len(segs)}")
  out, total = [], 0.0
  for i, s in enumerate(segs):
    where = f"segment {i}"
    if not isinstance(s, dict) or len([k for k in ("walk", "pose", "pause") if k in s]) != 1:
      errs.append(f'{where}: must have exactly one of "walk", "pose" or "pause"')
      continue
    if "pause" in s:
      d = _num(s["pause"], f"{where}: pause", errs, 0.1, 5.0)
      if d is not None:
        out.append(("pause", d))
        total += d
    elif "pose" in s:
      kfs, e = parse_keyframes(s["pose"])
      errs += [f"{where} (pose): {x}" for x in e]
      if not e:
        out.append(("pose", kfs))
        total += kfs[-1].t
    else:
      w, st = s.get("walk"), s.get("style", {}) or {}
      if not isinstance(w, dict) or not isinstance(st, dict):
        errs.append(f'{where}: "walk" (and "style", if given) must be objects')
        continue
      for k in w:
        if k not in WALK_KEYS:
          errs.append(f"{where}: unknown walk field {k!r} (use {', '.join(WALK_KEYS)})")
      for k in st:
        if k not in STYLE_KEYS:
          errs.append(f"{where}: unknown style field {k!r} (use {', '.join(STYLE_KEYS)})")
      args = {}
      for k in ("forward", "sideways", "turn", "duration"):
        if k in w or k == "duration":
          v = _num(w.get(k), f"{where}: walk.{k}", errs, *gait.LIMITS[k])
          if v is not None:
            args[k] = v
      for k in STYLE_KEYS:
        if k in st and not (k == "cadence" and st[k] is None):
          v = _num(st[k], f"{where}: style.{k}", errs, *gait.LIMITS[k])
          if v is not None:
            args[k] = v
      g = w.get("gait", "trot")
      if g not in gait.GAITS:
        errs.append(f"{where}: walk.gait must be one of {sorted(gait.GAITS)}")
      else:
        args["gait"] = g
      if all(abs(args.get(k, 0.0)) < 1e-6 for k in ("forward", "sideways", "turn")):
        errs.append(f'{where}: a walk with no speed and no turn: use {{"pause": seconds}} to stand still')
      if not errs:
        out.append(("walk", gait.Walk(**args)))
        total += args.get("duration", 0.0)
  if total > MAX_TOTAL_S:
    errs.append(f"the script lasts {total:.1f} s; keep it under {MAX_TOTAL_S:g} s")
  return out, errs


def has_walking(segments) -> bool:
  return any(kind == "walk" for kind, _ in segments)


def compose(segments) -> tuple[object, dict]:
  """The script as one motion, each segment starting where the last one stopped.
  Returns (md.Motion, info): info["static"] marks frames standing still or in a pose
  (where static balance must hold), info["spans"] each segment's frame range, and
  info["walk_foot_error_cm"] the worst IK miss on a walking foot."""
  anchor = (0.0, 0.0, 0.0)  # x, y, heading (deg) where the next segment starts, standing
  parts, static, spans, foot_err, frame = [], [], [], 0.0, 0
  for kind, seg in segments:
    if kind == "walk":
      m, p = gait.build(seg, start=anchor)
      foot_err = max(foot_err, gait.foot_errors_cm(m, p))
      anchor = p["end"]
      still = np.zeros(len(m.root_pos), bool)
    else:
      if kind == "pose":
        m = place(build_from_keyframes(seg), *anchor)
      else:
        m = md.build_motion([md.stand(0.0, anchor[0], anchor[1], anchor[2]),
                             md.stand(float(seg), anchor[0], anchor[1], anchor[2])], fps=FPS)
      still = np.ones(len(m.root_pos), bool)
    skip = 1 if parts else 0  # consecutive segments share their boundary frame; it's kept once
    start = frame - skip  # this segment's first frame in the whole motion
    spans.append((kind, start, start + len(m.root_pos)))
    parts.append(m)
    static.append(still[skip:])
    frame = start + len(m.root_pos)
  motion = parts[0]
  for m in parts[1:]:
    motion = concat_motions(motion, m)
  return motion, dict(static=np.concatenate(static), spans=spans, walk_foot_error_cm=foot_err)


def gate_script(motion, info: dict) -> dict:
  """verify.gate's checks for a composed script (see the module docstring)."""
  rep = md.check_motion(motion)
  c = contact_analysis(motion)
  reasons = []
  if rep["lowest_foot_bottom_m"] < GATE["min_lowest"]:
    reasons.append(f"a foot goes {-100 * rep['lowest_foot_bottom_m']:.1f} cm into the ground")
  if rep["lowest_body_point_m"] < GATE["min_lowest"]:
    reasons.append(f"the body goes {-100 * rep['lowest_body_point_m']:.1f} cm into the ground")
  if rep["max_joint_speed_rad_s"] > GATE["max_joint_speed"]:
    reasons.append(f"a joint moves at {rep['max_joint_speed_rad_s']:.0f} rad/s (limit {GATE['max_joint_speed']:.0f}): "
                   "slow that part down (a longer pose move, or a slower walk)")
  if rep["fraction_of_joint_samples_at_limit"] > GATE["max_limit_fraction"]:
    reasons.append("a joint sits at its limit: a pose or a walking style is out of reach")
  if info["walk_foot_error_cm"] > MAX_WALK_FOOT_ERROR_CM:
    reasons.append(f"a walking foot can't reach its foothold (off by {info['walk_foot_error_cm']:.1f} cm): "
                   "walk slower, turn less, or crouch less while walking")
  s = slide_stats(c["feet"], c["on"])
  if s["slide_worst_cm"] > GATE["max_slide_cm"]:
    reasons.append(f"foot {s['slide_worst_leg']} slides {s['slide_worst_cm']:.1f} cm on the ground")
  margin = np.where(info["static"], np.nan_to_num(c["support_margin"], nan=-1.0), 0.0)
  n_out, i_out = _longest_run(margin < -0.01)
  if n_out / FPS > GATE["max_unbalanced_s"]:
    reasons.append(f"Pupper is off balance for {n_out / FPS:.2f} s from t={i_out / FPS:.2f} s while standing or "
                   "posing: keep 3 feet down and shift the body away from a foot before lifting it")
  phys = physics_gate().replay(motion)
  walking = not info["static"].all()
  if not walking and phys["verdict"] == "FALLS":
    reasons.append(f"in a physics replay the robot falls over at t={phys['fell_at']:.2f} s")
  return dict(ok=not reasons, reasons=reasons, physics=phys, report=rep, slide=s, walking=walking)


def build_script(segments) -> tuple[object, dict, list[str]]:
  """Segments -> (motion, gate result, problems). A single pose segment takes exactly
  the old keyframe path (build, finalize, gate); anything else is composed."""
  if len(segments) == 1 and segments[0][0] == "pose":
    kfs = segments[0][1]
    built = build_from_keyframes(kfs)
    errs = reach_problems(built, kfs)
    motion, _, _ = finalize(built)
    g = gate(motion)
    return motion, dict(g, walking=False, spans=[("pose", 0, len(motion.root_pos))]), errs + g["reasons"]
  motion, info = compose(segments)
  g = dict(gate_script(motion, info), spans=info["spans"])
  return motion, g, g["reasons"]


def mirror(segments) -> list[tuple]:
  """The same script with left and right swapped (augmentation)."""
  from . import augment

  out = []
  for kind, seg in segments:
    if kind == "walk":
      out.append(("walk", gait.Walk(**{**seg.__dict__, "sideways": -seg.sideways, "turn": -seg.turn,
                                         "roll": -seg.roll})))
    elif kind == "pose":
      out.append(("pose", augment.mirror(seg)))
    else:
      out.append((kind, seg))
  return out


def to_json(segments) -> dict:
  """Segments back to the script format (to store, and to check by parsing again)."""
  from . import augment

  out = []
  for kind, seg in segments:
    if kind == "walk":
      d = {k: v for k, v in seg.__dict__.items()}
      out.append({"walk": {k: d[k] for k in WALK_KEYS if k in d},
                  "style": {k: d[k] for k in STYLE_KEYS if d.get(k) is not None}})
    elif kind == "pose":
      out.append({"pose": augment.to_items(seg)})
    else:
      out.append({"pause": seg})
  return {"segments": out}


def travel(motion) -> dict:
  """Where a motion ends relative to where it starts: distance (m) and heading change (deg)."""
  d = motion.root_pos[-1, :2] - motion.root_pos[0, :2]
  yaw = quat_to_rpy(motion.root_quat[-1])[2] - quat_to_rpy(motion.root_quat[0])[2]
  return dict(distance_m=round(float(np.hypot(*d)), 3), dx=round(float(d[0]), 3), dy=round(float(d[1]), 3),
              heading_deg=round(float((yaw + 180) % 360 - 180), 1))

