r"""Stage B output vocabulary (PSL_SENTENCE_PLAN.md, Addendum 7, B.2) from the stage-B clip index.

    .venv\Scripts\python -I scripts\psl_sent\b_vocab.py

Reads data/manifests/psl_b_clip_index.csv (run b_clip_index.py first) and data/manifests/psl_word_table.csv;
writes configs/psl_sent/b_vocab.json: the tokens (sorted; output index = position + 1, 0 = CTC blank), per token
the number of single-sign clips per source (dict, hfad), the cslr-only tokens, and per sentence source the label
tokens that have no single-sign clip. Re-run it after every new chunk: the vocabulary grows with the clips.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.b_labels import is_cslr_only, parse_label_tokens  # noqa: E402
from rumooz_ml.psl_sent.b_vocabulary import build_vocab  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data/manifests/psl_b_clip_index.csv"))
    ap.add_argument("--word-table", default=str(ROOT / "data/manifests/psl_word_table.csv"))
    ap.add_argument("--out", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    a = ap.parse_args(argv)
    with open(a.index, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    v = build_vocab(rows)
    with open(a.word_table, encoding="utf-8", newline="") as f:
        kinds: dict[str, set] = {}
        for r in csv.DictReader(f):
            kinds.setdefault(r["lemma"], set()).add(r["kind"])
    v["tokens_by_word_table_kind"] = dict(Counter(
        ("cslr_only" if t in v["cslr_only_tokens"] else "/".join(sorted(kinds.get(t, {"?"})))) for t in v["tokens"]))
    v["index_file"] = Path(a.index).name
    v["index_sha256"] = sha256_file(a.index)          # compared with the pack's info["index_sha256"] at run start
    # freeze gate (Addendum 7 v2, B.2): every CSLR label lemma that is not a cslr: token has a single-sign clip
    gate = {}
    with open(ROOT / "configs/psl_sent/cslr_glosses.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for t in parse_label_tokens(r["lemmas"]):
                if not is_cslr_only(t) and sum(v["counts"].get(t, {}).values()) == 0:
                    gate.setdefault(t, []).append(r["sentence_no"])
    v["freeze_gate"] = {"passed": not gate, "label_lemmas_without_single_sign_clip": gate}
    Path(a.out).write_text(json.dumps(v, indent=1), encoding="utf-8")
    print("FREEZE GATE " + ("PASSED: every CSLR label lemma has a single-sign clip" if not gate else
                            f"NOT PASSED: no single-sign clip for {gate} (lemma: sentence numbers)"))
    both = sum(1 for c in v["counts"].values() if c["dict"] and c["hfad"])
    print(f"tokens {v['n_tokens']} (dict only {sum(1 for c in v['counts'].values() if c['dict'] and not c['hfad'])}, "
          f"hfad only {sum(1 for c in v['counts'].values() if c['hfad'] and not c['dict'])}, both {both}, "
          f"cslr-only {len(v['cslr_only_tokens'])})")
    print("by word-table kind:", v["tokens_by_word_table_kind"])
    for s, miss in v["label_tokens_without_single_sign_clip"].items():
        print(f"{s}: {v['sentence_clips_all_tokens_in_vocab'][s]} of {v['sentence_clips_with_label'][s]} labelled clips "
              f"have every token in the vocabulary; tokens without a single-sign clip ({len(miss)}): "
              f"{', '.join(f'{k} ({n})' for k, n in list(miss.items())[:40])}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
