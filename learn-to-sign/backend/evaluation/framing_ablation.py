r"""Does sitting too close (elbows and resting hands out of the picture) change the verdict?
HFAD teacher videos, each scored as is and cropped like a learner sitting close to a laptop.
The app model has seen these signers in training, so the absolute numbers are high; only the change counts.

    python -m evaluation.framing_ablation        (from learn-to-sign/backend; needs the word model)

40 graded HFAD words (every n-th of words.csv), each as is, cropped to the top 75% ("mid": elbows leave the
picture) and to the top 55% ("close": shoulders at the bottom edge, like a learner close to a laptop), 4:3.
Result on 16 Dec 2026: pass 40/40 as is, 34/40 mid, 12/40 close. Written to results/framing_ablation.jsonl."""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
from scorer import checks
from scorer.attempt import points_from_video
from scorer.config import load_settings
from scorer.decide import decide, load_groups
from scorer.points import save_npz
from scorer.recogniser import Recogniser

from scorer.config import LEARNING as L
ev = {r['label']: r for r in csv.DictReader(open(L / 'results/word_evidence.csv'))}
words = [r for r in csv.DictReader(open(L / 'content/words.csv')) if r['kind'] == 'word' and r['model_label']
         and ev.get(r['model_label'], {}).get('grading_60') == 'on']
words = words[::max(1, len(words) // 40)][:40]
s = load_settings()
vids = Path(s.hfad_videos)
# keep the top part of the picture, 4:3: 'close' = down to just below the shoulders (elbows out), 'mid' = to the elbows
CROPS = {'as_is': None, 'mid': 0.75, 'close': 0.55}
rec = Recogniser.from_settings(s); rec.start()
assert rec.ready, rec.error
groups = load_groups(s.same_sign)
out = []
with tempfile.TemporaryDirectory() as tmp:
    for r in words:
        src = vids / r['video']
        for name, keep in CROPS.items():
            v = src
            if keep:
                v = Path(tmp) / f"{name}_{r['video']}"
                vf = f"crop=trunc(ih*{keep}*4/3/2)*2:trunc(ih*{keep}/2)*2:(iw-ih*{keep}*4/3)/2:0"
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(src), '-vf', vf, '-an', str(v)], check=True)
            clip = points_from_video(v, s)
            npz = save_npz(clip, Path(tmp) / f"{name}_{r['gloss']}.npz")
            fr, mv = checks.framing(clip), checks.movement(clip)
            row = {'word': r['word'], 'label': r['model_label'], 'crop': name, 'framing': fr.code, 'movement': mv.code}
            if fr.ok and mv.ok:
                top = rec.score(npz)['top']
                d = decide(top, r['model_label'], r['word'], 60.0, groups)
                row.update(verdict=d.verdict, first=top[0][0], share=round(top[0][1], 1))
            else:
                row.update(verdict='stopped')
            out.append(row); print(json.dumps(row), flush=True)
rec.close()
(L / 'results' / 'framing_ablation.jsonl').write_text('\n'.join(json.dumps(x) for x in out) + '\n')
