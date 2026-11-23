# Intake runbook: one HFAD replication archive, from the release page to "ready to use" (DRAFT, 23 Nov 2026)

For the plan `docs/ml/HFAD_REP12_PLAN.md` (DRAFT, not frozen). One archive = one person and one camera angle.
No model is run in any step. Run from `D:\rumooz` in PowerShell, one Python process at a time.
`<p>` = the person code exactly as in the archive name (for example `person207`); `<a>` = the angle (`front`).

**Status of the commands (checked 23 Nov 2026):**
- `scripts/hfad_rep_to_npz.py` and `scripts/analysis/hfad_rep_qc.py` are generic (flags checked with `--help` /
  argparse). `scripts/analysis/rep12_archive_check.py` is new (23 Nov) and was run on person205: its `role`,
  `archive` (without `--testzip`) and `converted` commands give the numbers in project log §33, and its archive hash
  in the freeze convention equals the one frozen in the person205 plan's Addendum 1 (`eb1631c6…`).
- `gh release list / view / download` flags were checked with `gh ... --help` (offline). Nothing was downloaded.
- Steps 7–9 need NEW scripts: the existing ones handle person205 only (table at the end). **Do not run the person205
  scripts on a new signer**: several write to fixed, hash-frozen paths.

**Never:** re-run `hfad_rep_to_npz.py` with `--signer person205` (it overwrites frozen files); run any
`hfad_rep_identity_*.py`, `rep_trim.py` or `rep_make_sets.py` (they write person205's frozen outputs and
`configs/rep_*.csv`); open an archive before its role is written down (step 1).

## Step 1. Read the archive NAME and write down the role (before downloading)

```powershell
gh release list -R sign-language-translator/sign-language-datasets
gh release view <tag> -R sign-language-translator/sign-language-datasets --json assets --jq ".assets[] | [.name, .size] | @tsv"
```

Find `pk-hfad-1_<p>_<a>.landmarks-mediapipe-v1m2p3-holistic-json.zip` (person205's was in tag `v0.0.4`, 552,607,912
bytes; project log §31, §33). Then, from the code alone:

```powershell
.venv\Scripts\python -I scripts\analysis\rep12_archive_check.py role --signer <p>
```

It prints `u` and `TEST` / `TRAIN` (plan §3: salt `rumooz-hfad-rep12-roles-v1`, TEST if u < 0.40). Write into the
project log **now**, with the time: archive name, release tag, size, `u`, role. Add the same row to
`configs/rep12_roles.csv` (new file; columns `code,angle,u,role,written_at,archive,tag`). person205 is the exception
(plan §3, D3). If `<p>` does not match `person` + digits, STOP: the converter's name pattern will skip every entry.

## Step 2. Download (needs Ali's OK, as for person205)

```powershell
New-Item -ItemType Directory -Force data\external\hfad_replications\<p>_<a>_raw
gh release download <tag> -R sign-language-translator/sign-language-datasets -p "pk-hfad-1_<p>_<a>.*" -D data\external\hfad_replications\<p>_<a>_raw
git check-ignore -v data\external\hfad_replications\<p>_<a>_raw\x
```

The last line must print the `.gitignore` rule `data/external/`. Disk: about 0.55 GB per archive (person205); it is
read straight from the zip, never unpacked (2.1 GB unpacked, log §33). Check free space on D: first.

## Step 3. Archive checks

```powershell
.venv\Scripts\python -I scripts\analysis\rep12_archive_check.py archive --zip data\external\hfad_replications\<p>_<a>_raw\pk-hfad-1_<p>_<a>.landmarks-mediapipe-v1m2p3-holistic-json.zip --signer <p> --angle <a> --testzip
```

Pass = exit code 0: exactly 788 entries, all for `<p>_<a>`; all 100 of our words (`hfad_gloss` in
`configs/test_pairs_100.csv`) present; model `MediapipeHolisticLandmarker:1.2.3`. Record `bytes`, `sha256_raw`,
`sha256_freeze_convention` (the one earlier Addenda use: SHA-256 after CRLF → LF, even for this binary file) and
`frame_size`. `--testzip` decompresses about 2 GB (CPU for a minute or so; not run on 23 Nov).

## Step 4. Convert to our npz

```powershell
Test-Path data\landmarks\hfad_rep\<p>_<a>
.venv\Scripts\python -I scripts\hfad_rep_to_npz.py --zip data\external\hfad_replications\<p>_<a>_raw\pk-hfad-1_<p>_<a>.landmarks-mediapipe-v1m2p3-holistic-json.zip --signer <p> --angle <a>
```

`Test-Path` must print `False` (the converter overwrites without asking). Expected last line:
`wrote 788 clips to ...\data\landmarks\hfad_rep\<p>_<a>; skipped 0 entries; validate failures: 0`. Output:
788 npz + `manifest.csv` (about 150 MB for person205), git-ignored under `data/landmarks/`.

## Step 5. Point statistics

```powershell
.venv\Scripts\python -I scripts\analysis\rep12_archive_check.py converted --dir data\landmarks\hfad_rep\<p>_<a>
```

Pass = exit 0: 788 of 788 valid, 100 of our words; on our 100 words median pose found ≥ 0.90, signing hand
≥ 0.25, left / right wrist match ≥ 0.90 (plan §9 item 4). A HOLD is not an exclusion: look by eye (step 6) and write
a dated note. person205 for comparison: pose 1.0, left hand 1.0, right hand 0.792 on our 100 (0.803 on all 788),
wrist match 1.0 / 1.0, 1080×1920, about 30 fps.

## Step 6. QC sheets and descriptive statistics

```powershell
.venv\Scripts\python -I scripts\analysis\hfad_rep_qc.py --rep data\landmarks\hfad_rep\<p>_<a> --sheets 3
```

Writes `data/qc/hfad_rep/<p>_<a>/stats.json` and `sheet_1..3.png` (12 words: this signer on top, HFAD-old below).
The PNGs are git-ignored and show a person's skeleton only; never push them. From `stats.json` record:
`found_in_replication` (must be 100), `replication_on_our_words.left_travel_share` (above 0.5 = left-handed;
person205 0.07), `left_missing` / `right_missing`, `sw_over_torso`, `sw_over_neck` (person205 0.65 / 1.75 vs HFAD-old
0.68 / 1.73, log §33), `left_dominant_clips_replication`.

**Look at every sheet by eye** and write down: points sit on the body and hands; the left (orange) and right (cyan)
hands are on the correct sides; the sign looks like the word; the signing hand is lost mid-sign in which words; any
frame that is clearly broken. If the hands look swapped in many words, STOP (HOLD).

## Step 7. Identity check (points only, both sides Tasks) [needs a new script]

Against HFAD-old, Hassan and the 16 dictionary signer groups (Tasks re-extractions in `data/landmarks/tasks/`),
and against every replication signer already converted (person205 included). The existing
`scripts/analysis/hfad_rep_identity_face_body.py` / `_tasks_face.py` / `_verdicts.py` hard-code
`hfad_rep/person205_front` and write to `results/analysis_hfad_rep/identity/` (frozen): do not run them.

Proposed `scripts/analysis/rep12_identity_face.py --signer <p> --angle <a>`: import the face geometry and the six
variants from `hfad_rep_identity_face_body.py` (as `_tasks_face.py` does), take the target and the candidate list as
arguments, add the other replication signers as candidates, keep the same-extractor criterion of `_tasks_face.py`
word for word (S, "different (strong)", "same (strong)", "cannot tell"), and write to
`results/analysis_hfad_rep12/identity/<p>_<a>/`. Consequences of each verdict are fixed in plan §3.

## Step 8. Same-sign review [needs new scripts]

TEST signer: all 100 words by eye; TRAIN signer: automatic distance for all, by eye for the 10 most distant (plan
§9 item 7, D9). The existing `hfad_rep_identity_review_sheets.py` hard-codes person205 and
`hfad_rep_identity_same_sign.py` holds person205's flags typed into the code; both write frozen files.

Proposed: `scripts/analysis/rep12_review_sheets.py --signer <p> --angle <a>` (rows per word: dictionary take 1 /
this signer / HFAD-old, frame ranges from `configs/st_dup_takes.csv`; sheets to `data/qc/hfad_rep12/<p>_<a>/review/`,
distances to `results/analysis_hfad_rep12/identity/<p>_<a>/review_distances.csv`) and
`scripts/analysis/rep12_same_sign.py --signer <p> --flags <csv>` (reads the reviewer's flags from a CSV with columns
`word_id,flag_vs_dictionary,flag_vs_hfad,note`, refuses a missing or unknown flag, writes
`<p>_same_sign.csv` and the clean subset).

## Step 9. TRAIN signers only: cut to the signing part [needs a new script]

`scripts/rep_trim.py` is person205-only (`P205_DIR`, `signer: person205`) and writes the frozen
`configs/rep_select.csv`: do not run it. Proposed `scripts/rep12_trim.py --signer <p> --angle <a>`: the same rule
imported (not copied) from `rumooz_ml.hassan.active_range` (pixel grid, rest pose pooled over this signer's 100
clips, whole-clip fallback under 40%), writing `configs/rep12_select_<p>_<a>.csv` and trim sheets to
`data/qc/hfad_rep12/<p>_<a>/trim/`. Look at every trim sheet; record fallbacks, median kept share, rest-frame share
whole → cut (person205: 0 fallbacks, 59%, 53.0% → 21.1%; person205 plan §5).

## Step 10. Record in the project log (one block per archive)

```
### <p>_<a> intake (<date, time PKT>)
- Role written <time> BEFORE download: u = ..., TEST/TRAIN (rule: HFAD_REP12_PLAN.md §3).
- Archive: <name>, tag <tag>, <bytes> bytes, sha256 raw ..., freeze convention ...; zip test ok.
- Entries 788 / 788; our 100 words present; model ...; frame size ...; fps ...
- Converted: 788 / 788 valid -> data/landmarks/hfad_rep/<p>_<a>/ (... MB).
- Points (our 100): pose ..., left hand ..., right hand ..., wrist match ... / ...; handedness (left travel share) ...
- Body proportions: sw/torso ..., sw/neck ...
- Eyeball (sheets 1-3, words ...): ...
- Identity: HFAD-old ..., Hassan ..., dictionary groups: ... different / ... cannot tell / ... same; other replication
  signers: ...  -> consequence by plan §3: ...
- Same-sign: ... same / ... variant / ... different (by eye: all / top 10); clean subset ... words.
- TRAIN only: trim fallbacks ..., kept ..., rest share ... -> ...
- Status: READY / HOLD (reason) / EXCLUDED (reason, dated, before any score).
- No model has been run on <p>_<a>.
```

## Stop conditions (STOP = do not use this signer until a dated note says why it may be used)

| Check | STOP / HOLD when | Step |
|---|---|---|
| Role written before the archive was opened | not written, or written after opening | 1 |
| Person code format | not `person` + digits (converter skips all) | 1 |
| Entries | not exactly 788 for this person and angle; zip test fails | 3 |
| Our 100 words | any missing | 3, 5 |
| Extractor | model string not `MediapipeHolisticLandmarker:1.2.3` | 3 |
| Conversion | any `validate` failure; output folder existed before | 4 |
| Points | median pose < 0.90, signing hand < 0.25, wrist match < 0.90 (HOLD and look) | 5 |
| Eyeball | hands swapped in many words, points off the body, signs not recognisable | 6 |
| Identity | same as Hassan (never trained on); same as a dictionary signer (TEST: descriptive only); same / cannot tell vs another replication signer (one role, one person) | 7 |
| Same-sign | review not finished before the look's freeze | 8 |
| TRAIN trim | cut not checked by eye | 9 |

## What must be generalised (existing person205-only code -> proposed new files)

| Existing (do not edit; several are hash-frozen in the person205 plan's Addendum 1) | person205-specific part | Proposed new file |
|---|---|---|
| `scripts/hfad_rep_to_npz.py` | none (generic `--signer`, `--angle`); but no 788 check and it overwrites | use as is, with steps 3–5 around it |
| `scripts/analysis/hfad_rep_qc.py` | none (generic `--rep`) | use as is |
| `scripts/analysis/hfad_rep_identity_face_body.py`, `_tasks_face.py`, `_verdicts.py` | target `hfad_rep/person205_front`, labels "person205", fixed output folder | `scripts/analysis/rep12_identity_face.py` |
| `scripts/analysis/hfad_rep_identity_signs.py`, `_review_sheets.py`, `_same_sign.py` | person205 paths; flags typed into the code; fixed outputs | `scripts/analysis/rep12_review_sheets.py`, `rep12_same_sign.py` |
| `scripts/rep_trim.py` | `P205_DIR`, signer name, writes `configs/rep_select.csv` | `scripts/rep12_trim.py` |
| `scripts/rep_common.py` | arms, test sets, `P205_*`, constants of the person205 plan | `scripts/rep12_common.py` (roles table, arms `ctrl` / `dup_k` / `rep_k` / `one_K`, z 1.96, floors 0.000420 / 0.000265) |
| `scripts/rep_make_sets.py` | person205 lists | `scripts/rep12_make_sets.py` |
| `scripts/rep_stats.py` | person205 questions and counted sets | `scripts/rep12_stats.py` (crossed bootstrap over words and people) |
| `scripts/rep_kaggle_kernels.py` | copies the working tree (`build_code`) | `scripts/rep12_kaggle_kernels.py`: bundle from `git archive <commit>`, then `scripts/kaggle_preflight.py` must exit 0 |
| `scripts/rep_kaggle_run.py` | test-set counts 100/41/273/100/41/100/100 | reuse if it reads the counts from the lists; otherwise `scripts/rep12_kaggle_run.py` |
| `tests/test_rep.py` | person205 | `tests/test_rep12.py` |

Before each upload (plan §11):

```powershell
.venv\Scripts\python -I scripts\kaggle_preflight.py --zip <built code zip> --grid <grid yaml, repo-relative> --reference results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid\ctrl__shots-2__seed-0.json
```

Exit 0 = upload; 1 = the printed file's line endings (or content, or the commit) are wrong; 2 = an input is missing.
