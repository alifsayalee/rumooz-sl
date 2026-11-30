"""Every external file name, column name and field name the stage-A code relies on, in ONE place.

If a helper's file comes out with other names, change them here only.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # D:/rumooz/sign-to-text

# ---------------------------------------------------------------- people and folders
# Fold k holds out FOLD_TEST_SIGNER[k]; it trains on the other two (plan section 3).
SIGNERS = ("hfad_m1", "person205", "person255")
FOLD_TEST_SIGNER = {1: "hfad_m1", 2: "person205", 3: "person255"}
FOLD_NAME = {1: "fold 1 (hfad_m1, different framing)", 2: "fold 2 (person205)", 3: "fold 3 (person255)"}
SIGNER_DIR = {                                       # relative to REPO
    "hfad_m1": "data/landmarks/tasks_full/hfad_full",
    "person205": "data/landmarks/hfad_rep_fixed/person205_front",
    "person255": "data/landmarks/hfad_rep_fixed/person255_front",
}
FILE_PREFIX = "pk-hfad-1_"                           # file = <SIGNER_DIR>/<FILE_PREFIX><gloss>.npz
N_ENTRIES = 788                                      # HFAD entries per person (775 signs + 13 sentences)

def clip_key(signer: str, gloss: str) -> str:
    """Key of one clip everywhere in this code: '<signer>/pk-hfad-1_<gloss>' (= clip index clip_id)."""
    return f"{signer}/{FILE_PREFIX}{gloss}"

def clip_relpath(signer: str, gloss: str) -> str:
    return f"{SIGNER_DIR[signer]}/{FILE_PREFIX}{gloss}.npz"

# ---------------------------------------------------------------- inputs
HFAD_INDEX = "data/manifests/hfad_index.csv"         # column below = the 788 HFAD glosses
HFAD_INDEX_GLOSS = "gloss"
SENTENCE_MAPPING = "data/raw/slt_parallel_texts/pk-sentence-mapping.json"
# JSON: list of blocks, each with "mapping": list of {"label": "pk-hfad-1_<gloss>", "components": [...]?}
MAPPING_LABEL, MAPPING_COMPONENTS = "label", "components"

CLIP_INDEX = "data/manifests/psl_clip_index.csv"     # data helper's file (one row per point file)
CI_ID = "clip_id"               # '<signer>/<file stem>' (same as clip_key)
CI_SIGNER = "signer_id"
CI_NPZ = "npz_path"             # relative to REPO
CI_NFRAMES = "n_frames"
CI_START = "sign_start"         # 0-based, inclusive
CI_END = "sign_end"             # 0-based, inclusive
CI_OK = "segment_ok"            # 1 = the cut rule decided; 0 = could not (clip is then used WHOLE)
CI_REAL = "is_real_sentence"    # 1 = one of the 13 real sentence clips
CI_COMPONENTS = "components"    # space-separated glosses, real sentences with a sign list only

SENTENCES = "data/sentences/psl_sentences_hfad_v0.jsonl"   # sentence helper's file (JSON lines)
# The gloss list of a sentence: the first of these fields present in a line; a list of glosses or a
# space-separated string. Glosses are exactly hfad_index.csv `gloss` (none contains a space).
SENT_GLOSS_FIELDS = ("lemmas", "glosses", "hfad_glosses", "signs", "gloss_seq", "sequence")
SENT_OPTIONAL_FIELDS = ("en", "text", "template", "kind")  # read for the record only, never used

FAMILIES = "configs/psl_sent/sign_families.csv"     # columns gloss, family (lenient WER)
FAM_GLOSS, FAM_FAMILY = "gloss", "family"

# ---------------------------------------------------------------- outputs
FOLDS_DIR = "configs/psl_sent/folds"
PACK_PATH = "kaggle_upload/psl_sent/psl_sent_points_v1.npz"
PACK_MANIFEST = "kaggle_upload/psl_sent/psl_sent_points_v1_manifest.csv"

# file names inside FOLDS_DIR
F_VOCAB = "vocab.json"
F_BANNED = "banned_sequences.json"
F_REAL = "real_sentences.json"
F_CONTAINED = "contained_runs.json"
F_LISTS_MANIFEST = "lists_manifest.json"

def f_forbidden(fold: int) -> str:
    return f"fold{fold}_forbidden.txt"

def f_tests(fold: int) -> str:
    return f"fold{fold}_tests.json"

def f_test2(fold: int) -> str:
    return f"fold{fold}_test2.jsonl"

TEST2_SEED = 20261201          # fixed seed of the test-2 lists (same written / random lists for every fold)
TEST2_N = 1000                 # per kind
