"""Request in, motion out, for scripts (v3): the keyframe pipeline (kflib.pipeline), with
walking. Same loop: the LLM writes, the checks answer in sentences, up to 3 attempts.

New for v3. The record is the same shape as pipeline.run_keyframes', plus "script" (the
parsed segments as JSON), "walking", "travel" (where the motion ends up) and "spans".
"""
from .llm import LLM, Stopwatch
from .pipeline import CFG, Config, _record, feedback
from .prompt import parse_json
from .script import build_script, has_walking, parse_script, to_json, travel
from .script_prompt import script_system


def run_script(req, llm: LLM, cfg: Config = CFG) -> dict:
  sw = Stopwatch(llm)
  user = f'Request: "{req["text"]}"'
  attempts, best = [], None
  for _ in range(cfg.kf_max_attempts):
    text = sw.llm(script_system(), user)
    errs, segs, motion, g = [], [], None, None
    try:
      segs, errs = parse_script(parse_json(text))
    except ValueError as e:
      errs = [str(e)]
    if not errs:
      with sw("build"):
        motion, g, errs = build_script(segs)
    attempts.append(dict(text=text, errors=errs))
    if motion is not None and (best is None or len(errs) < len(best[3])):
      best = (motion, segs, g, errs)
    if not errs:
      break
    user = feedback(f'Request: "{req["text"]}"', text, errs)
  if best is None:
    return _record("script", req, sw, None, None, attempts=attempts)
  motion, segs, g, errs = best
  if errs and g["ok"]:
    g = dict(g, ok=False, reasons=errs)
  return _record("script", req, sw, motion, g, attempts=attempts, script=to_json(segs), walking=has_walking(segs),
                 travel=travel(motion), spans=g.get("spans"))


def request_to_script(text: str, llm: LLM, cfg: Config = CFG, request_id: str = "request") -> dict:
  """One request -> its record ("ok", "reasons", "motion" as arrays: see motion_from_dict)."""
  return run_script(dict(id=request_id, text=text, kind="request"), llm, cfg)

