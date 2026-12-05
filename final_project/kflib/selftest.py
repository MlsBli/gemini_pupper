"""Self-tests for kflib: does each piece do what it claims?

    python -m kflib.selftest                       # parts 1-4 (CPU, no LLM, ~1 min)
    python -m kflib.selftest --runs <Drive>/pupper_generation_benchmark/runs
                                                   # + part 5: the regression against the benchmark

1. The benchmark's self-tests 5a, unchanged (the gate on motions we know).
2. Format errors come back as sentences Gemini can act on.
3. Round trips: motion dicts, and the npz the tracker loads.
4. Two keyframe motions join into a training library with no jump at the boundary
   (Phase 0, question 1: the tracker trains a library as one long motion).
5. Regression (with --runs): every keyframe result the benchmark saved is rebuilt from its stored
   keyframes and must match: the motion, the gate verdict, the metrics, and the prompt.
6. Phase 2: mirror and time scale, procedural motions, place / build_library, the dataset.
Nothing here calls an LLM or moves the robot.
"""
import argparse
import math
import pickle
import tempfile
from pathlib import Path

import numpy as np

from mjlab.tasks.tracking.config.pupper import motion_design as md
from mjlab.tasks.tracking.config.pupper.tricks import sit as course_sit

from . import augment
from .dataset import Dataset, build_library, place, split_of
from .keyframes import FPS, build_from_keyframes, parse_keyframes
from .metrics import evaluate
from .motion import motion_from_dict, motion_to_dict, quat_to_rpy
from .procedural import random_keyframes
from .request_gen import screen
from .prompt import EXAMPLE_SNEEZE, EXAMPLE_STEP, keyframe_system
from .verify import finalize, gate

RESULTS = []


def _check(name, ok, detail=""):
  print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
  RESULTS.append(bool(ok))
  return ok


def part1_gate():
  print("--- 1. The gate on motions we know (the benchmark's 5a)")
  stand = md.build_motion([md.stand(0.0), md.stand(2.0)], fps=FPS)
  g = gate(stand)
  _check("a still stand passes", g["ok"] and g["physics"]["verdict"] == "HOLDS UP", g["physics"]["verdict"])
  g = gate(md.build_motion(course_sit.keyframes(), fps=FPS))
  _check("the course's sit (a trained trick) passes", g["ok"], f"{g['physics']['verdict']} {g['reasons']}")
  k, _ = parse_keyframes(EXAMPLE_SNEEZE["keyframes"])
  g = gate(build_from_keyframes(k))
  _check("the course's sneeze (a trained trick) passes", g["ok"], f"{g['physics']['verdict']} {g['reasons']}")
  k, _ = parse_keyframes([{"t": 0, "pose": "stand"},
                          {"t": 0.5, "feet": {"front_r": [0, 0, 0.06], "front_l": [0, 0, 0.06]}, "hold": 1.0},
                          {"t": 2.0, "pose": "stand"}])
  g = gate(build_from_keyframes(k))
  _check("both front paws up for 1 s is rejected", not g["ok"], g["reasons"][0][:90] if g["reasons"] else "")
  k, _ = parse_keyframes([{"t": 0, "pose": "stand"}, {"t": 0.15, "body": {"dz": -0.07, "pitch": 30}}, {"t": 0.3, "pose": "stand"}])
  g = gate(build_from_keyframes(k))
  _check("a too-fast move is rejected", not g["ok"], g["reasons"][0][:90] if g["reasons"] else "")


def part2_format():
  print("\n--- 2. Format errors are sentences Gemini can act on")
  for name, items, expect in [
    ("a motion that doesn't end standing",
     [{"t": 0, "pose": "stand"}, {"t": 1.0, "body": {"dz": -0.03}}], "last keyframe must be"),
    ("keyframes out of time order",
     [{"t": 0, "pose": "stand"}, {"t": 1.0, "body": {"dz": -0.03}}, {"t": 0.5, "pose": "stand"}],
     "in time order"),
    ("an unknown foot",
     [{"t": 0, "pose": "stand"}, {"t": 0.5, "feet": {"tail": [0, 0, 0.02]}}, {"t": 1.0, "pose": "stand"}],
     "unknown foot 'tail'"),
    ("a body pose far out of range",
     [{"t": 0, "pose": "stand"}, {"t": 0.5, "body": {"pitch": 80}}, {"t": 1.0, "pose": "stand"}],
     "pitch must be within"),
  ]:
    _, errs = parse_keyframes(items)
    hit = [e for e in errs if expect in e]
    _check(f"{name} is rejected with a reason", bool(hit), (hit or errs or ["no error"])[0][:100])
  for name, ex in (("sneeze", EXAMPLE_SNEEZE), ("step", EXAMPLE_STEP)):
    _, errs = parse_keyframes(ex["keyframes"])
    _check(f"the prompt's {name} example is valid", not errs, "; ".join(errs)[:100])


def _sneeze():
  k, _ = parse_keyframes(EXAMPLE_SNEEZE["keyframes"])
  return build_from_keyframes(k)


def part3_roundtrip():
  print("\n--- 3. Round trips")
  m = _sneeze()
  back = motion_from_dict(motion_to_dict(m))
  same = all(np.array_equal(getattr(m, a), getattr(back, a)) for a in ("root_pos", "root_quat", "joint_pos"))
  _check("motion_from_dict(motion_to_dict(m)) is identical", same)
  with tempfile.TemporaryDirectory() as d:
    path = m.save_npz(Path(d) / "sneeze.npz")
    with np.load(path) as z:
      keys = {"joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"}
      T = len(m.root_pos)
      ok = (keys <= set(z.files) and float(z["fps"][0]) == 50.0 and z["joint_pos"].shape == (T, 12)
            and z["body_pos_w"].shape[:2] == (T, 13))
      _check("save_npz writes the tracker's arrays at 50 Hz (T frames, 12 joints, 13 bodies)", ok,
             f"fps {float(z['fps'][0])}, joint_pos {z['joint_pos'].shape}, body_pos_w {z['body_pos_w'].shape}")


def part4_joinable():
  print("\n--- 4. Keyframe motions join into a library with no jump")
  a = _sneeze()
  k, _ = parse_keyframes(EXAMPLE_STEP["keyframes"])
  b = build_from_keyframes(k)
  for name, m in (("sneeze", a), ("step", b)):
    for i, end in ((0, "starts"), (-1, "ends")):
      xy_mm = 1000 * float(np.linalg.norm(m.root_pos[i][:2]))
      yaw = abs(float(quat_to_rpy(m.root_quat[i])[2]))
      _check(f"{name} {end} at the origin, facing +x", xy_mm <= 5.0 and yaw <= 1.0, f"{xy_mm:.1f} mm, yaw {yaw:.2f} deg")
  try:
    lib = md.concat_clips([md.Clip("sneeze", a), md.Clip("step", b)])
    seam = len(a.root_pos) - 1  # the frame the two clips share
    jump_mm = 1000 * float(np.abs(np.diff(lib.root_pos[seam - 1:seam + 2], axis=0)).max())
    _check("md.concat_clips joins them, root moves under 5 mm a frame at the seam",
           jump_mm < 5.0 and len(lib.clips) == 2, f"{jump_mm:.2f} mm, clips {[c['name'] for c in lib.clips]}")
  except ValueError as e:
    _check("md.concat_clips joins them", False, str(e))


def part5_regression(runs: Path):
  print(f"\n--- 5. Regression against the benchmark's saved results in {runs}")
  if not runs.is_dir():
    _check("the results folder exists", False, f"no folder {runs}")
    return
  files = sorted(runs.rglob("results.pkl"))  # runs/<experiment>/results.pkl, at any depth
  if not files:
    inside = sorted(p.name for p in runs.iterdir())[:10]
    _check("found results.pkl files", False, f"none under {runs}; it contains {inside or 'nothing'}")
    return
  recs = []
  for f in files:
    with f.open("rb") as fh:  # our own benchmark results (the notebook wrote them)
      recs += [(f.parent.name, r) for r in pickle.load(fh) if r.get("option") == "1_keyframes"]
  usable = [(e, r) for e, r in recs if r.get("keyframes") and r.get("motion") is not None]
  if not _check("found saved keyframe results", bool(usable),
                f"{len(usable)} of {len(recs)} keyframe records in {len(files)} results.pkl have keyframes and a motion"):
    return
  bad_motion, bad_verdict, bad_metrics = [], [], []
  for exp, r in usable:
    tag = f"{exp}/{r['request_id']}/rep{r.get('rep', 0)}"
    interp = (r.get("config") or {}).get("kf_interp", "spline")
    built = build_from_keyframes(augment.from_record(r["keyframes"]), interp)
    motion, pre, slow = finalize(built)
    stored = r["motion"]
    if any(np.shape(stored[a]) != np.shape(getattr(motion, a)) for a in ("root_pos", "root_quat", "joint_pos")):
      bad_motion.append(f"{tag}: {len(motion.root_pos)} frames vs {len(stored['root_pos'])} stored")
      continue
    diff = max(float(np.abs(np.asarray(stored[a]) - getattr(motion, a)).max()) for a in ("root_pos", "root_quat", "joint_pos"))
    if diff > 1e-6:
      bad_motion.append(f"{tag}: differs by {diff:.2e}")
    met = evaluate(motion)
    old = r.get("metrics") or {}
    if old.get("physics") != met["physics"]:
      bad_verdict.append(f"{tag}: {met['physics']} vs {old.get('physics')} stored")
    off = {k: (met[k], v) for k, v in old.items() if k in met and v != met[k]
           and not (isinstance(v, float) and isinstance(met[k], float) and math.isclose(v, met[k], abs_tol=1e-6))}
    if off:
      bad_metrics.append(f"{tag}: {dict(list(off.items())[:3])}")
  n = len(usable)
  _check("every rebuilt motion matches the stored one (to 1e-6)", not bad_motion, f"{n - len(bad_motion)}/{n}; " + "; ".join(bad_motion[:3]))
  _check("every physics verdict matches", not bad_verdict, f"{n - len(bad_verdict)}/{n}; " + "; ".join(bad_verdict[:3]))
  _check("every evaluate() number matches", not bad_metrics, f"{n - len(bad_metrics)}/{n}; " + "; ".join(bad_metrics[:3]))
  prompts = [p for p in runs.rglob("keyframes_*.txt") if p.parent.name == "prompts"]
  if not prompts:
    print("note  no saved prompts (runs/<experiment>/prompts/keyframes_*.txt): prompt check skipped")
    return
  latest = max(prompts, key=lambda p: p.name.split("_", 1)[1])
  same = latest.read_text(encoding="utf-8") == keyframe_system()
  _check("keyframe_system() is the benchmark's last keyframe prompt, character for character", same, latest.parent.parent.name)


def part6_phase2():
  print("\n--- 6. Phase 2 pieces: augmentation, procedural motions, the dataset, the library")
  k, _ = parse_keyframes(EXAMPLE_STEP["keyframes"])  # lifts back_r
  m = augment.mirror(k)
  twice = augment.mirror(m)
  _check("mirroring twice gives the original keyframes",
         all(np.allclose(a.body, b.body) and a.feet.keys() == b.feet.keys() for a, b in zip(k, twice)))
  lifted = {leg for kf in m for leg, v in kf.feet.items() if v[2] > 0}
  _check("the mirrored step lifts back_l instead of back_r", lifted == {"back_l"}, str(lifted))
  mk, errs = augment.check(m)
  g = gate(build_from_keyframes(mk))
  _check("the mirrored step passes the gate", not errs and g["ok"], "; ".join(errs + g["reasons"])[:100])
  slow, _ = augment.check(augment.time_scale(k, 1.25))
  _check("time x1.25 makes it 25% longer", abs(slow[-1].t - 1.25 * k[-1].t) < 1e-6, f"{slow[-1].t:.3f} s")
  _, errs = augment.check(augment.time_scale(k, 0.3))
  _check("too fast a time scale is rejected (keyframes closer than 0.08 s)", any("apart" in e for e in errs),
         (errs or ["no error"])[0][:80])
  _check("procedural: the same seed gives the same keyframes", random_keyframes(7) == random_keyframes(7))
  items = random_keyframes(7)
  _, errs = parse_keyframes(items)
  _check("procedural: seed 7 is a valid keyframe list, stand to stand",
         not errs and items[0].get("pose") == "stand" and items[-1].get("pose") == "stand", "; ".join(errs)[:80])

  sneeze = _sneeze()
  moved = place(sneeze, 0.1, -0.05, 30.0)
  same = (np.allclose(moved.joint_pos, sneeze.joint_pos) and np.allclose(moved.root_pos[:, 2], sneeze.root_pos[:, 2])
          and np.allclose(moved.root_pos[0, :2], [0.1, -0.05]) and abs(quat_to_rpy(moved.root_quat[0])[2] - 30) < 1e-6)
  _check("place() moves and turns a motion on the ground, nothing else", same)
  lib = build_library({"a": moved, "b": sneeze})
  seam = len(moved.root_pos) - 1
  jump_mm = 1000 * float(np.abs(np.diff(lib.root_pos[seam - 1:seam + 2, :2], axis=0)).max())
  _check("build_library places each motion where the last one ended (no jump)", jump_mm < 1.0, f"{jump_mm:.2f} mm")
  low = motion_from_dict({"root_pos": sneeze.root_pos - [0, 0, 0.02], "root_quat": sneeze.root_quat,
                          "joint_pos": sneeze.joint_pos})
  try:
    build_library({"a": sneeze, "low": low})
    _check("build_library refuses a seam where the height jumps", False, "no error")
  except ValueError as e:
    _check("build_library refuses a seam where the height jumps", "height" in str(e), str(e)[:80])

  for text, expect in [("Do a big dramatic sneeze!", "held out"), ("give me ten push-ups", "held out"),
                       ("sit down and shake my hand", "held out"), ("Shake your body like a wet dog", "benchmark"),
                       ("lift your front left paw 3 cm off the ground", "duplicate")]:
    why = screen(text, ["Lift your front-left paw 3 cm off the ground."])
    _check(f"request filter catches {text!r}", bool(why) and why.startswith(expect), str(why))
  for text in ("wiggle your hips three times", "shake your head no", "crouch down 4 cm and look right",
               "lift your front left paw 5 cm off the ground"):
    why = screen(text, ["Lift your front-left paw 3 cm off the ground."])
    _check(f"request filter keeps {text!r}", why is None, str(why))

  _check("split by group: stable, ~10% validation",
         split_of("proc_00001") == split_of("proc_00001")
         and 5 <= sum(split_of(f"g{i}") == "val" for i in range(1000)) / 10 <= 15)
  with tempfile.TemporaryDirectory() as d:
    ds = Dataset(d)
    g = gate(sneeze)
    row = ds.add("sneeze", sneeze, source="test", group="g_sneeze", gate_result=g, kind="test")
    back = ds.load_motion("sneeze")
    _check("Dataset.add writes the npz, record and manifest row; it loads back",
           ds.ids() == {"sneeze"} and ds.record("sneeze")["verdict"] == row["verdict"]
           and np.abs(back.joint_pos - sneeze.joint_pos).max() < 1e-5)
    try:
      ds.add("sneeze", sneeze, source="test", group="g_sneeze", gate_result=g)
      _check("Dataset never overwrites a motion", False, "second add succeeded")
    except FileExistsError:
      _check("Dataset never overwrites a motion", True)


def part7_walking():
  print()
  print("--- 7. v3: walking (gait.py, script.py)")
  import math as _m

  from . import gait
  from .procedural import random_script
  from .script import build_script, compose, gate_script, mirror, parse_script, travel
  from .script_prompt import EXAMPLES

  for w in (gait.Walk(forward=0.2, duration=2), gait.Walk(forward=0.1, turn=30, duration=3, body_dz=-0.03),
            gait.Walk(sideways=-0.1, duration=2), gait.Walk(forward=0.08, duration=3, gait="walk")):
    p = gait.plan(w)
    f, c = p["feet"], p["contact"]
    moved = max(float(np.abs(f[i + 1, k] - f[i, k]).max()) for i in range(len(f) - 1) for k in range(4)
                if c[i, k] and c[i + 1, k])
    dist = float(np.linalg.norm(np.diff(p["root_pos"][:, :2], axis=0), axis=1).sum())  # along the path (a curve is longer than its chord)
    want = _m.hypot(w.forward, w.sideways) * w.duration
    label = f"{w.gait} fwd {w.forward} side {w.sideways} turn {w.turn}"
    _check(f"walk plan ({label}): goes the distance asked", abs(dist - want) <= 0.02 * max(want, 0.05) + 1e-3,
           f"{dist:.3f} m vs {want:.3f}")
    _check(f"walk plan ({label}): turns the angle asked", abs(p["end"][2] - w.turn * w.duration) < 0.5,
           f"{p['end'][2]:.1f} vs {w.turn * w.duration:.1f} deg")
    _check(f"walk plan ({label}): planted feet never slide; ends with all feet down", moved < 1e-9 and c[-10:].all(),
           f"moved {moved:.2e} m")
  p = gait.plan(gait.Walk(forward=0.2, duration=2))
  c = p["contact"]
  _check("trot: diagonal pairs step together (front_r with back_l)", (c[:, 0] == c[:, 3]).all() and (c[:, 1] == c[:, 2]).all())

  m, p = gait.build(gait.Walk(forward=0.2, turn=20, duration=2))
  rep = md.check_motion(m)
  _check("walk with IK: every foot reaches its foothold (< 0.5 cm)", gait.foot_errors_cm(m, p) < 0.5, f"{gait.foot_errors_cm(m, p)} cm")
  _check("walk with IK: joints under 15 rad/s, nothing in the ground", rep["max_joint_speed_rad_s"] < 15
         and rep["lowest_foot_bottom_m"] > -0.003 and rep["lowest_body_point_m"] > -0.003, str(rep))

  for name, bad, expect in [("an unknown walk field", {"segments": [{"walk": {"speed": 0.2, "duration": 2}}]}, "unknown walk field"),
                            ("a speed out of range", {"segments": [{"walk": {"forward": 1.0, "duration": 2}}]}, "must be in"),
                            ("a walk that goes nowhere", {"segments": [{"walk": {"duration": 2}}]}, "pause"),
                            ("two kinds in one segment", {"segments": [{"walk": {"forward": 0.1, "duration": 1}, "pause": 1}]}, "exactly one")]:
    _, errs = parse_script(bad)
    hit = [e for e in errs if expect in e]
    _check(f"script: {name} is refused with a reason", bool(hit), (hit or errs or ["no error"])[0][:90])

  for req, ex in EXAMPLES.items():
    segs, errs = parse_script(ex)
    if errs:
      _check(f"prompt example '{req}' parses", False, "; ".join(errs)[:100])
      continue
    motion, info = compose(segs)
    g = gate_script(motion, info)
    _check(f"prompt example '{req}' builds and passes the checks", g["ok"], "; ".join(g["reasons"])[:100])
  segs, _ = parse_script(EXAMPLES["walk in a circle to the left"])
  tv = travel(compose(segs)[0])
  _check("a full circle ends where it started", tv["distance_m"] < 0.05 and abs(tv["heading_deg"]) < 2, str(tv))

  old = parse_keyframes(EXAMPLE_SNEEZE["keyframes"])[0]
  m_old, _, _ = finalize(build_from_keyframes(old))
  m_new, _, _ = build_script(parse_script({"keyframes": EXAMPLE_SNEEZE["keyframes"]})[0])
  _check("the old keyframe format gives exactly the same motion as before", np.array_equal(m_old.joint_pos, m_new.joint_pos))

  segs, _ = parse_script({"segments": [{"walk": {"forward": 0.1, "turn": 30, "duration": 2}}]})
  a, b = travel(compose(segs)[0]), travel(compose(mirror(segs))[0])
  _check("mirror: the mirrored walk turns the other way, same distance",
         abs(a["heading_deg"] + b["heading_deg"]) < 0.5 and abs(a["distance_m"] - b["distance_m"]) < 1e-3, f"{a} vs {b}")
  _check("procedural scripts: the same seed gives the same script", random_script(3) == random_script(3))
  ok = sum(not parse_script(random_script(s))[1] for s in range(20))
  _check("procedural scripts parse (at least 18 of 20 seeds)", ok >= 18, f"{ok}/20")


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--runs", type=Path, help="the benchmark's runs/ folder (on Drive) for part 5")
  args = ap.parse_args()
  part1_gate()
  part2_format()
  part3_roundtrip()
  part4_joinable()
  part6_phase2()
  part7_walking()
  if args.runs:
    part5_regression(args.runs)
  else:
    print("\n--- 5. Regression: skipped (pass --runs <the benchmark's runs/ folder>)")
  print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
  raise SystemExit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
  main()
