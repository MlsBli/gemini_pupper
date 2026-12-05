"""Walking, as a reference motion: a velocity command and a style in, body path and feet out.

New for v3 (walking). Gemini describes a walk by its speed, direction, turning and
style; this module works out where the body goes and where every foot is, at 50 Hz,
and IK (md.build_motion) turns that into joint angles. The gait is the CS 123 one
the course's walking policies track on the real robot (pupper-mjlab
tasks/pupper_gait/mdp/gait_reference.py): a diagonal trot, feet down 2/3 of each
cycle, 1.5 Hz, half-stride about 5 cm. A slow 4-beat walk (3 feet always down) is
the alternative.

How the feet move (the same idea as a Raibert controller, but planned ahead, since
the whole body path is known before the motion starts):
  - a foot on the ground stays exactly where it landed (no sliding);
  - each foot lifts on its leg's phase of the gait clock and swings (min-jerk
    forward, a sine arc up) to its next foothold;
  - the next foothold is where the foot would sit under the body, at its standing
    offset, at the middle of the coming stance; so the leg is upright mid-stance
    and reaches equally forward and back.
A walk starts and ends standing: speed and style fade in and out, and after the
body stops, every leg takes one more step to its place under the body.

Speeds are averages: "forward 0.2 for 2 s" travels 0.4 m, "turn 45 for 2 s" turns
90 deg, so a request with numbers comes out right.
"""
import dataclasses
import math

import numpy as np

from mjlab.tasks.tracking.config.pupper import motion_design as md

from .motion import FPS, H, LEGS, STAND_FEET

# The gaits: when each leg lands, as a fraction of the cycle (front_r, front_l, back_r, back_l),
# and the fraction of the cycle each foot is on the ground.
GAITS = {
  "trot": dict(touchdown=(0.0, 0.5, 0.5, 0.0), duty=2 / 3),  # diagonal pairs (course: _GAIT_TOUCHDOWN)
  "walk": dict(touchdown=(0.75, 0.25, 0.5, 0.0), duty=0.75),  # one foot at a time: back_l, front_l, back_r, front_r
}
CADENCE_HZ = {"trot": 1.5, "walk": 1.0}  # course STABLE_GAIT_FREQUENCY for the trot
MAX_HALF_STRIDE_M = 0.06  # a longer stride raises the cadence instead (course trot: 0.05)
RAMP_S = 0.4  # speed and style fade in and out over this long

# What a walk may ask for (Gemini's limits; the checks and the tracker decide the rest).
LIMITS = dict(forward=(-0.3, 0.35), sideways=(-0.15, 0.15), turn=(-60.0, 60.0), duration=(0.5, 8.0),
              body_dz=(-0.05, 0.02), pitch=(-15.0, 15.0), roll=(-10.0, 10.0), sway=(0.0, 10.0),
              bob=(0.0, 0.02), step_height=(0.02, 0.08), cadence=(0.8, 2.5))


@dataclasses.dataclass
class Walk:
  forward: float = 0.0  # m/s, average over the walk (+ = the way the body faces)
  sideways: float = 0.0  # m/s (+ = left)
  turn: float = 0.0  # deg/s (+ = left)
  duration: float = 2.0  # s
  gait: str = "trot"
  body_dz: float = 0.0  # m: body height change while walking (- = crouched)
  pitch: float = 0.0  # deg (+ = nose down)
  roll: float = 0.0  # deg (+ = lean right)
  sway: float = 0.0  # deg: side-to-side roll in time with the steps
  bob: float = 0.0  # m: up-and-down bounce in time with the steps
  step_height: float = 0.04  # m: how high each foot lifts
  cadence: float | None = None  # steps cycles per second; None = the gait's default, raised for long strides


def _envelope(t: np.ndarray, total: float, ramp: float) -> np.ndarray:
  """0 -> 1 -> 0 with smooth (cosine) ramps at both ends."""
  up = np.clip(t / ramp, 0, 1)
  down = np.clip((total - t) / ramp, 0, 1)
  return 0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))


def _min_jerk(s):
  return s * s * s * (10 - 15 * s + 6 * s * s)


def plan(w: Walk, start=(0.0, 0.0, 0.0)) -> dict:
  """The body path and the feet for one walk, starting standing at start = (x, y, yaw_deg).

  Returns per-frame arrays: t, root_pos (T, 3), root_rpy_deg (T, 3), feet (T, 4, 3)
  in LEGS order, and contact (T, 4) (True = foot on the ground).
  """
  if w.gait not in GAITS:
    raise ValueError(f"gait {w.gait!r}: choose from {sorted(GAITS)}")
  g = GAITS[w.gait]
  dt = 1.0 / FPS
  ramp = min(RAMP_S, w.duration / 3)
  # Peak command, so the average over the ramps is what was asked (distance = speed x duration).
  peak = w.duration / max(w.duration - ramp, 1e-6)
  speed = math.hypot(w.forward, w.sideways)
  cadence = w.cadence or CADENCE_HZ[w.gait]
  stance_s = g["duty"] / cadence
  if speed * peak * stance_s / 2 > MAX_HALF_STRIDE_M:  # a long stride: step faster instead
    cadence = speed * peak * g["duty"] / (2 * MAX_HALF_STRIDE_M)
    stance_s = g["duty"] / cadence
  last_lift = w.duration + 1.0 / cadence  # every leg lifts once more after the body stops, then stays down
  swing_s = (1 - g["duty"]) / cadence
  n = int(round((last_lift + swing_s + 0.25) * FPS)) + 1
  t = np.arange(n) * dt

  # The body path: integrate the (faded) command in the body's own frame.
  env = np.where(t <= w.duration, _envelope(t, w.duration, ramp), 0.0)
  x, y, yaw = start[0], start[1], math.radians(start[2])
  root_xy, yaw_deg = np.zeros((n, 2)), np.zeros(n)
  for i in range(n):
    root_xy[i] = (x, y)
    yaw_deg[i] = math.degrees(yaw)
    e = env[i] * peak
    c, s = math.cos(yaw), math.sin(yaw)
    x += (c * w.forward - s * w.sideways) * e * dt
    y += (s * w.forward + c * w.sideways) * e * dt
    yaw += math.radians(w.turn) * e * dt

  phase = cadence * t  # the gait clock
  style_env = _envelope(t, last_lift, ramp)  # style fades out over the last steps
  rpy = np.zeros((n, 3))
  rpy[:, 0] = w.roll * style_env + w.sway * style_env * np.sin(2 * np.pi * phase)
  rpy[:, 1] = w.pitch * style_env
  rpy[:, 2] = yaw_deg
  z = H + w.body_dz * style_env + w.bob * style_env * 0.5 * (1 - np.cos(4 * np.pi * phase))
  root = np.column_stack([root_xy, z])

  def nominal(i, leg):
    """Where `leg` stands under the body at frame i (its standing offset, turned with the body)."""
    a = math.radians(yaw_deg[i])
    off = STAND_FEET[leg][:2]
    return np.array([root_xy[i, 0] + math.cos(a) * off[0] - math.sin(a) * off[1],
                     root_xy[i, 1] + math.sin(a) * off[0] + math.cos(a) * off[1], md.FOOT_RADIUS])

  feet = np.zeros((n, 4, 3))
  contact = np.ones((n, 4), bool)
  for k, leg in enumerate(LEGS):
    td = g["touchdown"][k]
    planted = nominal(0, leg)
    lift_from, target, swinging = planted, planted, False
    for i in range(n):
      u = (phase[i] - td) % 1.0  # where this leg is in its own cycle: 0 = touchdown, swing over [duty, 1)
      if not swinging and u >= g["duty"] and t[i] < last_lift:  # lift off: plan this step's foothold
        swinging, lift_from = True, planted
        t_land = t[i] + (1 - u) / cadence
        j = min(int(round((t_land + stance_s / 2) * FPS)), n - 1)  # the middle of the coming stance
        target = nominal(j, leg)
      elif swinging and u < g["duty"]:  # landed
        swinging, planted = False, target
      if swinging:
        s = (u - g["duty"]) / (1 - g["duty"])
        p = lift_from + (target - lift_from) * _min_jerk(s)
        p[2] = md.FOOT_RADIUS + w.step_height * math.sin(math.pi * s)
        feet[i, k], contact[i, k] = p, False
      else:
        feet[i, k] = planted
  return dict(t=t, root_pos=root, root_rpy_deg=rpy, feet=feet, contact=contact, cadence=cadence,
              end=(float(root_xy[-1, 0]), float(root_xy[-1, 1]), float(yaw_deg[-1])))


def build(w: Walk, start=(0.0, 0.0, 0.0)):
  """The walk as an md.Motion (IK on every frame), plus its plan."""
  p = plan(w, start)
  frames = [md.Keyframe(float(ti), tuple(p["root_pos"][i]), tuple(p["root_rpy_deg"][i]),
                        feet={leg: tuple(p["feet"][i, k]) for k, leg in enumerate(LEGS)})
            for i, ti in enumerate(p["t"])]
  return md.build_motion(frames, fps=FPS), p


def foot_errors_cm(motion, p) -> float:
  """The worst distance (cm) between a planned foot and where IK put it (reach problems)."""
  from .motion import KIN

  worst = 0.0
  for i in range(len(motion.root_pos)):
    got = KIN.feet(motion.root_pos[i], motion.root_quat[i], motion.joint_pos[i])
    worst = max(worst, max(float(np.linalg.norm(got[leg] - p["feet"][i, k])) for k, leg in enumerate(LEGS)))
  return round(100 * worst, 2)
