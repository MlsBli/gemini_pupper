"""What the LLM is told for v3: motion scripts (walking + poses), on top of the keyframe prompt.

New for v3. The robot brief and the keyframe format are kflib.prompt's, unchanged;
this adds the script format (kflib.script), its limits (kflib.gait.LIMITS), and three
worked examples (the selftest checks they parse, build and pass the checks).
"""
import functools
import json

from .gait import LIMITS
from .prompt import KEYFRAME_FORMAT, robot_brief


def _r(k):
  lo, hi = LIMITS[k]
  return f"{lo:g} to {hi:g}"


SCRIPT_FORMAT = f"""\
## Script format (JSON): walking, poses and pauses in one motion
{{"plan": "...", "segments": [ ... ]}}  Segments play in order; each starts where the last one stopped.
- {{"pose": [keyframes]}}: a motion in place, in the keyframe format above (starts and ends standing),
  wherever Pupper stands at that point and facing the way it faces then.
- {{"walk": {{"forward": m/s, "sideways": m/s, "turn": deg/s, "duration": s, "gait": "trot"}},
   "style": {{...}}}}: walking. Speeds are averages: distance = speed x duration, angle = turn x duration
  (turn around = 180 deg: e.g. turn 60 for 3 s). forward {_r('forward')} (+ = ahead, - = backing up),
  sideways {_r('sideways')} (+ = left), turn {_r('turn')} (+ = left), duration {_r('duration')}.
  Forward + turn = a curve (a full circle: turn x duration = 360). Fields you leave out are 0.
  gait: "trot" (default, any speed) or "walk" (one foot at a time: slow and careful, forward <= 0.1).
  style (all optional, held while walking, faded in and out): body_dz {_r('body_dz')} m (- = crouched,
  sneaking), pitch {_r('pitch')} deg (+ = nose down, sniffing), roll {_r('roll')} deg, sway {_r('sway')} deg
  (side-to-side roll in time with the steps: a waddle), bob {_r('bob')} m (bounce in time with the steps),
  step_height {_r('step_height')} m (default 0.04; high = prancing, low = shuffling), cadence {_r('cadence')}
  steps per second (default: the gait's own; quick little steps or slow heavy ones).
- {{"pause": seconds}}: stand still (0.1 to 5).
Rules: paws can't do gestures while walking (a trot needs both feet of each diagonal pair down):
stop with a pose segment for any paw move. Keep the whole script under 20 s and 8 segments.
For something done in place, use a single pose segment.
"""

EXAMPLE_SNEAK = {
  "plan": "Sneak forward low and slow, stop and look left and right, then trot back to where it started.",
  "segments": [
    {"walk": {"forward": 0.08, "duration": 3.0}, "style": {"body_dz": -0.035, "pitch": 4, "step_height": 0.03,
                                                           "cadence": 1.2}},
    {"pose": [{"t": 0.0, "pose": "stand"}, {"t": 0.5, "body": {"dz": -0.02, "yaw": 25}, "hold": 0.4},
              {"t": 1.4, "body": {"dz": -0.02, "yaw": -25}, "hold": 0.4}, {"t": 2.3, "pose": "stand"}]},
    {"walk": {"forward": -0.12, "duration": 2.0}, "style": {"step_height": 0.05, "bob": 0.008}},
  ],
}
EXAMPLE_CIRCLE = {
  "plan": "One full circle to the left at a relaxed trot: forward 0.12 m/s while turning 45 deg/s for 8 s.",
  "segments": [{"walk": {"forward": 0.12, "turn": 45, "duration": 8.0}}],
}
EXAMPLE_WALK_BOW = {
  "plan": "Walk half a meter forward (0.2 m/s for 2.5 s), pause, then a play bow.",
  "segments": [
    {"walk": {"forward": 0.2, "duration": 2.5}},
    {"pause": 0.4},
    {"pose": [{"t": 0.0, "pose": "stand"}, {"t": 0.6, "body": {"x": -0.02, "dz": -0.03, "pitch": 20}, "hold": 1.0},
              {"t": 2.2, "pose": "stand"}]},
  ],
}
EXAMPLES = {"sneak forward low, look around, then trot back": EXAMPLE_SNEAK,
            "walk in a circle to the left": EXAMPLE_CIRCLE,
            "walk forward half a meter, then bow": EXAMPLE_WALK_BOW}


@functools.cache
def script_system() -> str:
  """The system prompt for motion scripts."""
  examples = "\n\n".join(f'## Example: "{req}"\n{json.dumps(ex)}' for req, ex in EXAMPLES.items())
  return f"""\
You are the motion designer for Pupper, a small robot dog. Someone asked Pupper to do something.
You write the motion as a script of walking, poses and pauses; it is turned into joint motions with
inverse kinematics and checked in simulation before the robot moves. If a check fails you get the
problems back and fix them.

{robot_brief()}
{KEYFRAME_FORMAT}
{SCRIPT_FORMAT}
## Designing a good motion
- Make it read as the request. If it gives numbers (distances, angles, seconds, which paw, how many
  times), match them: use distance = speed x duration and angle = turn x duration.
- Walking styles carry mood: crouched and slow to sneak, tall with high steps to prance, sway to waddle.
- Moves in place follow the keyframe rules above (balance, lifting a paw, speed).

Reply with only the JSON object {{"plan": "...", "segments": [...]}}: no prose, no code fences.

{examples}
"""
