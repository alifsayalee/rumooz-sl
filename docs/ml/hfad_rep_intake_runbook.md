# Intake runbook: one HFAD replication archive, from the release page to "ready to use" (DRAFT v2, 23 Nov 2026)

For the plan `docs/ml/HFAD_REP12_PLAN.md` (DRAFT v2, not frozen). One archive = one person and one camera angle.
No model is run in any step. Run from `D:\rumooz` in PowerShell, one Python process at a time.
`<p>` = the person code exactly as in the archive name (for example `person255`); `<a>` = the angle (`front`).

**Status of the commands (checked 23 Nov 2026):**
- `scripts/hfad_rep_to_npz.py` and `scripts/analysis/hfad_rep_qc.py` are generic (flags checked with `--help` /
  argparse).
- `scripts/analysis/rep12_archive_check.py` (v2: reads the model string of EVERY entry, requires 788 distinct glosses,
  checks the SIGNING hand) was run on person205: `archive` (without `--testzip`) and `converted` pass and give the
  numbers of project log §33 (right hand is the signing hand, found in a median of 0.792 of frames on our 100 words);
  its archive hash in the freeze convention equals the one frozen in the person205 plan's Addendum 1 (`eb1631c6…`).
  Tests: `tests/test_rep12_archive_check.py` (synthetic data).
- `gh release list / view / download` flags were checked with `gh ... --help` (offline). Nothing was downloaded by
  the writer of this runbook.
- Steps 7–9 use scripts another helper is building now (`rep12_identity_face.py`, `rep12_review_sheets.py`,
  `rep12_same_sign.py`, `rep12_trim.py`); their flags are not verified here. **Do not run the person205 scripts on a
  new signer**: several write to fixed, hash-frozen paths.

**Never:** re-run `hfad_rep_to_npz.py` with `--signer person205` (it overwrites frozen files); run any
`hfad_rep_identity_*.py`, `rep_trim.py` or `rep_make_sets.py` (they write person205's frozen outputs and
`configs/rep_*.csv`); open an archive before its role is written down (step 1); open any run JSON, prediction file,
logits or `aggregate.md` of this plan's kernels before the scorer has passed its gates (plan §8).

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

It prints `u` and `rule_role` (plan §3: salt `rumooz-hfad-rep12-roles-v1`, TEST if u < 0.40). Write into the project
log **now**, with the time: archive name, release tag, size, `u`, role. Add a row to `configs/rep12_roles.csv`, whose
columns are:

`person_code,angle,u,role,rule_role,identity_group,written_at_pkt,archive_name_seen,note`

- `role` = `rule_role` except for person205's identity group (always TEST) and a group with a locked role (plan §3);
- `identity_group` = the signer's own code until step 7 puts it in a group;
- `written_at_pkt` = the time the row is written (before the download); `note` says when the name was first seen.

Example (already in the file): `person255,front,0.9127,TRAIN,TRAIN,person255,2026-11-23 16:09,...`.
If `<p>` does not match `person` + digits, STOP: the converter's name pattern will skip every entry.

## Step 2. Download (needs Ali's OK, as for person205 and person255)

```powershell
New-Item -ItemType Directory -Force data\external\hfad_replications\<p>_<a>_raw
gh release download <tag> -R sign-language-translator/sign-language-datasets -p "pk-hfad-1_<p>_<a>.*" -D data\external\hfad_replications\<p>_<a>_raw
git check-ignore -v data\external\hfad_replications\<p>_<a>_raw\x
```

The last line must print the `.gitignore` rule `data/external/`. Disk: about 0.55 GB per archive (person205); it is
read straight from the zip, never unpacked (2.1 GB unpacked, log §33). Check free space on D: first.

## Step 3. Archive checks (plan §9, N1–N3)

```powershell
.venv\Scripts\python -I scripts\analysis\rep12_archive_check.py archive --zip data\external\hfad_replications\<p>_<a>_raw\pk-hfad-1_<p>_<a>.landmarks-mediapipe-v1m2p3-holistic-json.zip --signer <p> --angle <a> --testzip
```

Pass = exit code 0: exactly 788 entries, all for `<p>_<a>`; 788 distinct glosses; all 100 of our words
(`hfad_gloss` in `configs/test_pairs_100.csv`) present; model `MediapipeHolisticLandmarker:1.2.3` in every entry;
every entry's metadata description equals its file stem; zip test ok. Record `bytes`, `sha256_raw`,
`sha256_freeze_convention` (the one earlier Addenda use: SHA-256 after CRLF → LF, even for this binary file) and the
`models` count. `--testzip` decompresses about 2 GB (CPU for a minute or so; not run on 23 Nov). Without
`--testzip` the check reads only the first 4 KB of each entry (the metadata block opens each JSON).

## Step 4. Convert to our npz (N4)

```powershell
Test-Path data\landmarks\hfad_rep\<p>_<a>
.venv\Scripts\python -I scripts\hfad_rep_to_npz.py --zip data\external\hfad_replications\<p>_<a>_raw\pk-hfad-1_<p>_<a>.landmarks-mediapipe-v1m2p3-holistic-json.zip --signer <p> --angle <a>
```

`Test-Path` must print `False` (the converter overwrites without asking). Expected last line:
`wrote 788 clips to ...\data\landmarks\hfad_rep\<p>_<a>; skipped 0 entries; validate failures: 0`. Output:
788 npz + `manifest.csv` (about 150 MB for person205), git-ignored under `data/landmarks/`.

## Step 5. Point statistics (N4–N7)

```powershell
.venv\Scripts\python -I scripts\analysis\rep12_archive_check.py converted --dir data\landmarks\hfad_rep\<p>_<a>
```

Pass = exit 0: 788 of 788 valid; 100 of our words; on our 100 words median pose found ≥ 0.90; the **signing hand**
(the hand whose pose wrist travels more, summed over our 100 words; printed as `signing_hand`) found in a median
≥ 0.25 of frames (`signing_hand_rate_our_100`); left and right wrist match ≥ 0.90. These are the plan's numeric
exclusion criteria N4–N7: a FAIL excludes the signer (dated note in the log). person205 for comparison: pose 1.0,
signing hand right 0.792 (resting left hand 1.0), wrist match 1.0 / 1.0, left share of wrist travel 0.25 (sum over
our 100 clips; `hfad_rep_qc.py` gives 0.07 as a per-clip median), 1080×1920, about 30 fps.

## Step 5b. Pose-glitch repair (plan v3 §9a, N9; added 24 Nov 2026)

```powershell
.venv\Scripts\python -I scripts\rep12_fix_glitches.py --signer <p> --angle <a>
```

Writes repaired COPIES to `data/landmarks/hfad_rep_fixed/<p>_<a>/` (same file names; a file with no repaired run is
copied byte for byte; `manifest.csv` copied; `glitch_manifest.csv` with per-file counts and SHA-256 before / after)
and `results/analysis_hfad_rep12/<p>_<a>/glitch_fix_summary.json` (N9 on our 100 words: clips with a run longer than
15 frames, glitch-frame share; FAIL above 5 clips or 5%). `data/landmarks/hfad_rep/` is never written. Record the N9
numbers and `glitch_manifest_sha256` in the log. Look by eye at 3 repaired clips before and after. From here on, steps
8 and 9 read the repaired copies (`--root data\landmarks\hfad_rep_fixed`). person205: 788 byte-identical files, 0 glitch
frames (run 24 Nov). Plan v3.1: a bad frame is a glitch frame OR a swapped frame (shoulders on the other side from the
file's usual one); runs of bad frames are repaired, and bad frames are counted again in the copies. person255 (v3.1
run, 24 Nov): 552 bad frames (400 glitch, 293 swapped) in 224 runs in 138 files, longest run 15, all repaired, 0 left;
N9 on our 100 words: 46 bad frames (0.57%) in 13 clips, no long run, PASS.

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
hands are on the correct sides; the sign looks like the word; in which words the signing hand is lost mid-sign; any
clearly broken frame. **Before any kernel result of this plan has been seen**, a bad finding may hold or exclude the
signer (dated note with the reason). **After** that, it can only be noted: only N1–N8 can exclude (plan §9, M10).

## Step 7. Identity check (points only, both sides Tasks) [script being built: `rep12_identity_face.py`]

Against HFAD-old, Hassan and the 16 dictionary signer groups (Tasks re-extractions in `data/landmarks/tasks/`),
and against every replication signer already converted (person205 included). The existing
`scripts/analysis/hfad_rep_identity_face_body.py` / `_tasks_face.py` / `_verdicts.py` hard-code
`hfad_rep/person205_front` and write to `results/analysis_hfad_rep/identity/` (frozen): do not run them.

The new script must keep the same-extractor criterion of `_tasks_face.py` word for word (S, "different (strong)",
"same (strong)", "cannot tell") and write to `results/analysis_hfad_rep12/identity/<p>_<a>/`. Then apply plan §3:
same / cannot tell vs another replication signer → one `identity_group` (transitive; person205's group TEST; a locked
role wins; otherwise smallest u); same as Hassan → never trained on; same as a dictionary group → TEST descriptive
only; "cannot tell" vs a dictionary group → recorded, no role change. Update `identity_group` (and `role` if the
group rule changes it) in `configs/rep12_roles.csv`, with a dated note. Must be finished before the look's freeze.

## Step 8. Same-sign review [scripts being built: `rep12_review_sheets.py`, `rep12_same_sign.py`]

TEST signer: all 100 words by eye; TRAIN signer: automatic distance for all, by eye for the 10 most distant (plan
§9 item 7, D9). Automatic distance on the repaired copies (step 5b):
`.venv\Scripts\python -I scripts\analysis\rep12_same_sign.py distances --signer <p> --angle <a> --root data\landmarks\hfad_rep_fixed`
(an existing flags file is never overwritten; its `auto_distance` / `auto_rank` columns keep the values of the run that
wrote it). The existing `hfad_rep_identity_review_sheets.py` hard-codes person205 and
`hfad_rep_identity_same_sign.py` holds person205's flags typed into the code; both write frozen files: do not run.

## Step 9. TRAIN signers only: cut to the signing part [script being built: `rep12_trim.py`]

`scripts/rep_trim.py` is person205-only (`P205_DIR`, `signer: person205`) and writes the frozen
`configs/rep_select.csv`: do not run it. The new script uses the same rule (imported from
`rumooz_ml.hassan.active_range`: pixel grid, rest pose pooled over this signer's 100 clips, whole-clip fallback under
40%). Look at every trim sheet; record fallbacks, median kept share, rest-frame share whole → cut (person205:
0 fallbacks, 59%, 53.0% → 21.1%; person205 plan §5). The cut is made on the repaired copies (plan v3 §9a):
`.venv\Scripts\python -I scripts\rep12_trim.py --signer <p> --angle <a> --root data\landmarks\hfad_rep_fixed`
(`--force` to replace an earlier cut; `npz_path` then names `hfad_rep_fixed/`; `auto_distance` is read from
`same_sign_distances.csv`, so run step 8's distances first).

## Step 10. Record in the project log (one block per archive)

```
### <p>_<a> intake (<date, time PKT>)
- Name first seen <time>; role row written <time> BEFORE download: u = ..., rule_role ..., role ... (plan §3).
- Archive: <name>, tag <tag>, <bytes> bytes, sha256 raw ..., freeze convention ...; zip test ok.
- Entries 788 / 788; 788 distinct glosses; our 100 words present; model in all 788 entries ...
- Converted: 788 / 788 valid -> data/landmarks/hfad_rep/<p>_<a>/ (... MB); frame size ...; fps ...
- Points (our 100): pose ..., signing hand (<left/right>) ..., resting hand ..., wrist match ... / ...;
  left share of wrist travel ...
- Body proportions: sw/torso ..., sw/neck ...
- Eyeball (sheets 1-3, words ...): ...
- Identity: HFAD-old ..., Hassan ..., dictionary groups: ... different / ... cannot tell / ... same; other replication
  signers: ...  -> identity_group ..., consequence by plan §3: ...
- Same-sign: ... same / ... variant / ... different (by eye: all / top 10); clean subset ... words.
- TRAIN only: trim fallbacks ..., kept ..., rest share ... -> ...
- Glitch repair (N9): ... glitch frames in ... files; long runs ...; our 100: ... clips with a long run, ...% -> PASS/FAIL;
  glitch_manifest sha256 ...
- Status: READY / EXCLUDED (N1–N9 number, or judgement before any kernel result; dated).
- No model has been run on <p>_<a>.
```

Then write the status into `configs/rep12_intake.csv` (read by `scripts/rep12_make_sets.py`; a signer with no roles
row, or not READY, is never used): `person_code,angle,intake,same_as,scored_in_kernel,note` with intake READY /
EXCLUDED / PENDING, same_as empty / hassan / dictionary / hfad (step 7), scored_in_kernel yes once a kernel of this
plan used the signer (its role is then locked). person205 needs a row too (READY).

## Stop conditions

| Check | STOP when | Step | Kind |
|---|---|---|---|
| Role written before the archive was opened | not written, or written after opening | 1 | process |
| Person code format | not `person` + digits (converter skips all) | 1 | process |
| N1 entries | not exactly 788 for this person and angle, or not 788 distinct glosses | 3 | numeric |
| N2 our 100 words | any missing | 3, 5 | numeric |
| N3 extractor / zip | any entry's model string not `MediapipeHolisticLandmarker:1.2.3`; zip test fails | 3 | numeric |
| N4 conversion | any `validate` failure; output folder existed before | 4, 5 | numeric |
| N5 pose | median pose found < 0.90 on our 100 words | 5 | numeric |
| N6 signing hand | signing hand found in a median < 0.25 of frames on our 100 words | 5 | numeric |
| N7 wrist match | median left or right wrist match < 0.90 | 5 | numeric |
| N9 pose glitches | more than 5 of our 100 clips keep a run longer than 15 frames, or more than 5% glitch frames | 5b | numeric |
| N8 identity | same as Hassan (never trained on); same as a dictionary signer (TEST: descriptive only) | 7 | rule |
| Eyeball | hands swapped in many words, points off the body, signs not recognisable | 6 | judgement, only before any kernel result |
| Same-sign | review not finished before the look's freeze | 8 | process |
| TRAIN trim | cut not checked by eye | 9 | process |

## What must be generalised (existing person205-only code -> new files)

| Existing (do not edit; several are hash-frozen in the person205 plan's Addendum 1) | person205-specific part | New file (status 23 Nov) |
|---|---|---|
| `scripts/hfad_rep_to_npz.py` | none (generic `--signer`, `--angle`); but no 788 check and it overwrites | use as is, with steps 3–5 around it |
| `scripts/analysis/hfad_rep_qc.py` | none (generic `--rep`) | use as is |
| (none) | archive / converted-set checks | `scripts/analysis/rep12_archive_check.py` (done, v2) |
| `scripts/analysis/hfad_rep_identity_face_body.py`, `_tasks_face.py`, `_verdicts.py` | target `hfad_rep/person205_front`, labels "person205", fixed output folder | `scripts/analysis/rep12_identity_face.py` (being built) |
| `scripts/analysis/hfad_rep_identity_signs.py`, `_review_sheets.py`, `_same_sign.py` | person205 paths; flags typed into the code; fixed outputs | `scripts/analysis/rep12_review_sheets.py`, `rep12_same_sign.py` (being built) |
| `scripts/rep_trim.py` | `P205_DIR`, signer name, writes `configs/rep_select.csv` | `scripts/rep12_trim.py` (being built) |
| `scripts/rep_common.py` | arms, test sets, `P205_*`, constants of the person205 plan | `scripts/rep12_common.py` (built 24 Nov, not run on real data yet: roles / intake / groups, minimum split, K ≤ 6 smallest u, `one_K` rotation, arms `ctrl` / `dup_K` / `rep_K` / `one_K_r<r>`, test sets, z 1.645, floors 0.000420 / 0.000265, leak guard) |
| `scripts/rep_make_sets.py` | person205 lists | `scripts/rep12_make_sets.py` (built 24 Nov; lists with repeated rows, new test lists, grid YAML, design record; `--check`; needs `configs/rep12_intake.csv`) |
| `scripts/rep_stats.py` | person205 questions and counted sets | `scripts/rep12_stats.py` (built 24 Nov; tested on synthetic grids only; `--addendum "## Addendum N"`; gates print no metric) |
| `scripts/rep_kaggle_kernels.py` | copies the working tree (`build_code`) | `scripts/rep12_kaggle_kernels.py` (built 24 Nov): bundle from `git archive <commit>` + vendored OpenHands, then `scripts/kaggle_preflight.py` must exit 0 (checked offline on HEAD with the person205 grid YAML: PASSED, 8f9ea3ffc3cc) |
| `scripts/rep_kaggle_run.py` | test-set counts 100/41/273/100/41/100/100; prints each run's metrics | `scripts/rep12_kaggle_run.py` (built 24 Nov, not run on Kaggle): same set-up checks, its own claim-mode workers (one condition per `one_K` rank), and **every per-test-set metric filtered out of the console** |
| `tests/test_rep.py` | person205 | `tests/test_rep12.py` (synthetic), `tests/test_rep12_fix.py` (glitch repair), `tests/test_rep12_intake.py` |
| (none) | pose-glitch repair | `scripts/rep12_fix_glitches.py` (built and run 24 Nov; step 5b) |

Before each upload (plan §11):

```powershell
.venv\Scripts\python -I scripts\kaggle_preflight.py --zip <built code zip> --grid <grid yaml, repo-relative> --reference results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid\ctrl__shots-2__seed-0.json
```

Exit 0 = upload; 1 = the printed file's line endings (or content, or the commit) are wrong; 2 = an input is missing.
After the run: do not open its outputs until the scorer has passed its gates (plan §8).
