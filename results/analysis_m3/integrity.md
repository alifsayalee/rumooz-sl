# M3 integrity check

Script: `scripts/analysis/m3_integrity.py`. 45 checks, 0 failed.

| # | check | result | detail |
|---|---|---|---|
| 1 | 1. 30 grid run JSONs, exactly the expected set | PASS | 30 found |
| 2 | 1. 30 grid __pred.csv files, exactly the expected set | PASS | 30 found |
| 3 | 2. identical 'git_commit' in all 30 runs | PASS | "2c2697f" |
| 4 | 2. identical 'data_hash' in all 30 runs | PASS | "afbaa05a4e01" |
| 5 | 2. identical 'loader_cfg' in all 30 runs | PASS | {"canvas_aspect": 1.7777778, "interp_parts": ["lhand", "rhand"], "max_gap_s": 0.0, "missing_xy": [-3.78, -2.94], "target_fps": 25.0, "vis_threshold": null, "xy_ |
| 6 | 2. identical 'train_cfg' in all 30 runs | PASS | {"augment": true, "backbone_lr_mult": 0.1, "batch_size": 32, "bn_recalibrate": false, "epochs": 200, "eval_pad": "none", "fixed_len": 64, "grad_clip": 5.0, "lab |
| 7 | 2. identical 'env' in all 30 runs | PASS | {"cuda": "12.8", "gpu": "Tesla T4", "numpy": "2.1.3", "python": "3.13.15", "torch": "2.11.0+cu128"} |
| 8 | 2. identical 'device' in all 30 runs | PASS | "cuda" |
| 9 | 2. identical 'eval_pad' in all 30 runs | PASS | "none" |
| 10 | 2. identical 'n_classes' in all 30 runs | PASS | 100 |
| 11 | 2. identical 'n_test' in all 30 runs | PASS | 100 |
| 12 | 2. identical 'n_test_full' in all 30 runs | PASS | 93 |
| 13 | 2. identical 'n_test_clean' in all 30 runs | PASS | 48 |
| 14 | 2. identical 'config_file' in all 30 runs | PASS | "/kaggle/tmp/rumooz_code/rumooz/configs/experiments/m3_grid.yaml" |
| 15 | 2. commit is 2c2697f (not dirty) | PASS | 2c2697f |
| 16 | 2. GPU Tesla T4, device cuda | PASS | {'python': '3.13.15', 'torch': '2.11.0+cu128', 'numpy': '2.1.3', 'cuda': '12.8', 'gpu': 'Tesla T4'} |
| 17 | 2. 200 epochs in every run | PASS |  |
| 18 | 2. 100 classes, 100 / 93 / 48 test clips | PASS |  |
| 19 | 2. n_train = 100 x shots | PASS |  |
| 20 | 2. seed / shots / condition in JSON match the file name | PASS |  |
| 21 | 2. model spec (checkpoint path) of each run = m3_grid.yaml | PASS |  |
| 22 | 2. loader settings = m3_grid.yaml | PASS | {'target_fps': 25.0, 'max_gap_s': 0.0, 'canvas_aspect': 1.7777778, 'missing_xy': [-3.78, -2.94]} |
| 23 | 2. training settings = m3_grid.yaml (except epochs 200, log_every) | PASS |  |
| 24 | 2. pretrained weights loaded for (b)/(c), not for scratch | PASS |  |
| 25 | 2. only the classifier head is missing when loading checkpoints (strict load; raw_dpc has no head at all) | PASS | include_dpc: missing=['final_fc.1.bias', 'final_fc.1.weight'] ckpt_classes=263; include_slgcn: missing=['decoder.classifier.bias', 'decoder.classifier.weight'] ckpt_classes=263; include_stgcn: missing=['decoder.classifier.bias', 'decoder.classifier.weight'] ckpt_classes=263; raw_dpc: missing=['final |
| 26 | 2. no skipped (non-finite) training steps | PASS | {} |
| 27 | 2. every run fits its training set (eval-mode train loss < 0.5) | PASS | worst ('include_slgcn__shots-1__seed-0', 0.3282) |
| 28 | 3. every __pred.csv lists the 100 HFAD clips of test_pairs_100.csv in the same order | PASS |  |
| 29 | 3. top-1/top-5 recomputed from predictions == run JSON (all/full/clean), top-5 lists valid, npz = HFAD file | PASS | [] |
| 30 | 3. m3_final_aggregate.csv mean/sd == recomputed from the 30 run JSONs | PASS | 10 rows; [] |
| 31 | 3. m3_final_aggregate.md shows the same strings as the CSV | PASS |  |
| 32 | 4. clean = the 48 words with verdict 'same' in same_sign_review_pass1.csv | PASS | 48 |
| 33 | 4. full = 100 minus 6 'different' minus 8060 house (bad HFAD clip: a different HFAD signer) | PASS | excluded ['1199', '4106', '4324', '5312', '5314', '5990', '8060'] |
| 34 | 5. grid session used the pilot session's m3_selection.json (identical) | PASS |  |
| 35 | 5. selection (smallest budget within 1 pp of best pilot mean) reproduced from the 45 pilot JSONs | PASS | {'stgcn_scratch': 200, 'include_stgcn': 200, 'include_slgcn': 200, 'raw_dpc': 200, 'include_dpc': 200} |
| 36 | 5. pilot scored only dictionary takes (no HFAD file in any pilot prediction) | PASS | n_test={92} |
| 37 | 5. pilot runs: commit 2c2697f, T4, epochs as labelled, same loader as the grid | PASS | {('2c2697f', 'Tesla T4', True, True)} |
| 38 | 5. (note) chosen budget is the largest one tried for every condition (cap binding) | PASS | 5/5 at 200 |
| 39 | 6. grid data hash reproduced from packaged landmarks + repo pairs/subsets files | PASS | afbaa05a4e01 vs afbaa05a4e01 |
| 40 | 6. pilot data hash reproduced (pairs file only, no subsets) | PASS | 7017c8dffee9 vs 7017c8dffee9 |
| 41 | 6. all 200 npz files (100 PSL + 100 HFAD) present in the package | PASS | 200 |
| 42 | 7. Kaggle code copy (.py/.yaml/.csv/.json) byte-identical to git 2c2697f | PASS | 110 files compared; [] |
| 43 | 7. (note) files in the code copy that are not in the commit (untracked, not used by pilot/grid) | PASS | ['configs/experiments/m3_prelim_cpu.yaml'] |
| 44 | 7. GIT_COMMIT file in the code package = 2c2697f | PASS |  |
| 45 | 7. uploaded rumooz-code.zip: every file that exists in 2c2697f is byte-identical | PASS | [] |
