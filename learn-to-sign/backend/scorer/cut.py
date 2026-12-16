"""The sign out of a try: the frames between rest and rest, as Ali's cut rule finds them.

A learner's try is a few seconds of camera with one sign in it, mostly rest before and after. The word model
learned from clips that hold little more than the sign, and it reads long rest badly: the same HFAD sign of
"you" with 3.5 s of rest added before and 3 s after was read as "prostrate" (80%); cut back to the sign it
was "you" (100%). On 40 words with 2 s of rest added on each side: 31/40 pass whole, 40/40 cut, and
cutting clips without added rest changes nothing (40/40); evaluation/rest_ablation.py. So a try is cut with Ali's own
`segment_sign` (sign-to-text/scripts/psl_sent/psl_data_common.py, which pads the cut a little) before the
model reads it. A try the rule cannot cut is scored whole.
"""
from __future__ import annotations

from .checks import C
from .points import Clip


def sign_part(clip: Clip) -> tuple[Clip, tuple[int, int] | None]:
    seg = C.segment_sign(clip.xy75, fps=clip.fps, width=clip.width, height=clip.height, repeats=False)
    a, b = int(seg["sign_start"]), int(seg["sign_end"])
    if not (seg["segment_ok"] or seg["reason"] == "uneven_runs") or b <= a or (a == 0 and b >= clip.n_frames - 1):
        return clip, None
    return Clip(clip.xy75[a:b + 1], clip.vis[a:b + 1], clip.t_ms[a:b + 1], clip.fps, clip.width, clip.height), (a, b)
