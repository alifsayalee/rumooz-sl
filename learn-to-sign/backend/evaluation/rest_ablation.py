r"""Does rest before and after the sign change the answer, and does cutting the try (scorer/cut.py) undo it?

    python -m evaluation.rest_ablation        (from learn-to-sign/backend; needs the word model)

The 40 graded HFAD words of evaluation/framing_ablation.py, each scored four ways: as is, cut, with 2 s of
still rest added before and after (as a learner's 6 s try has), and that padded clip cut. Pass at 60%.
Written to results/rest_ablation.jsonl. The app model has seen these signers, so only the changes count.
"""
import csv, json, subprocess, tempfile
from pathlib import Path
from scorer.attempt import points_from_video
from scorer.config import LEARNING as L, load_settings
from scorer.cut import sign_part
from scorer.decide import decide, load_groups
from scorer.points import save_npz
from scorer.recogniser import Recogniser

ev = {r['label']: r for r in csv.DictReader(open(L / 'results/word_evidence.csv'))}
words = [r for r in csv.DictReader(open(L / 'content/words.csv')) if r['kind'] == 'word' and r['model_label']
         and ev.get(r['model_label'], {}).get('grading_60') == 'on']
words = words[::max(1, len(words) // 40)][:40]
s = load_settings()
rec = Recogniser.from_settings(s); rec.start()
groups = load_groups(s.same_sign)
out = []
with tempfile.TemporaryDirectory() as tmp:
    for r in words:
        src = Path(s.hfad_videos) / r['video']
        padded = Path(tmp) / r['video']
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(src), '-vf',
                        'tpad=start_duration=2:start_mode=clone:stop_duration=2:stop_mode=clone', '-an', str(padded)], check=True)
        for name, v in (('as_is', src), ('padded', padded)):
            clip = points_from_video(v, s)
            for how, c in (('whole', clip), ('cut', sign_part(clip)[0])):
                top = rec.score(save_npz(c, Path(tmp) / f'{name}_{how}_{r["gloss"]}.npz'))['top']
                d = decide(top, r['model_label'], r['word'], 60.0, groups)
                row = {'word': r['word'], 'clip': name, 'scored': how, 'frames': c.n_frames, 'verdict': d.verdict,
                       'first': top[0][0], 'share': round(top[0][1], 1)}
                out.append(row); print(json.dumps(row), flush=True)
rec.close()
(L / 'results' / 'rest_ablation.jsonl').write_text('\n'.join(json.dumps(x) for x in out) + '\n')
