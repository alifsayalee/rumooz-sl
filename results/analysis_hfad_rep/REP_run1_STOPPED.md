# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md)

Grid: `results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.
Unexpected run files in the grid folder (not read by any rule): none.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `D:\rumooz\results\kaggle_alifsayali_rumooz-st-ft\results\st_grid`): **reproduction fail**

- ctrl__shots-2__seed-0: logits differ (hfad max |diff| 1.41; hassan max |diff| 0.975; paksign max |diff| 1.91)
- ctrl__shots-2__seed-1: logits differ (hfad max |diff| 1.4; hassan max |diff| 1.61; paksign max |diff| 1.42)
- ctrl__shots-2__seed-2: logits differ (hfad max |diff| 1.99; hassan max |diff| 1.26; paksign max |diff| 1.4)
- ctrl__shots-2__seed-3: logits differ (hfad max |diff| 1.05; hassan max |diff| 1.38; paksign max |diff| 1.35)
- ctrl__shots-2__seed-4: logits differ (hfad max |diff| 1.79; hassan max |diff| 1.95; paksign max |diff| 1.57)
- ctrl__shots-2__seed-5: logits differ (hfad max |diff| 1.49; hassan max |diff| 2.72; paksign max |diff| 1.77)
- dup__shots-2__seed-0: logits differ (hfad max |diff| 2.76; hassan max |diff| 2.47; paksign max |diff| 2.47)
- dup__shots-2__seed-1: logits differ (hfad max |diff| 1.96; hassan max |diff| 3.32; paksign max |diff| 3.1)
- dup__shots-2__seed-2: logits differ (hfad max |diff| 2.79; hassan max |diff| 3.35; paksign max |diff| 2)
- dup__shots-2__seed-3: logits differ (hfad max |diff| 3.07; hassan max |diff| 2.44; paksign max |diff| 3.4)
- dup__shots-2__seed-4: logits differ (hfad max |diff| 2.39; hassan max |diff| 3.42; paksign max |diff| 2.98)
- dup__shots-2__seed-5: logits differ (hfad max |diff| 2.44; hassan max |diff| 2.18; paksign max |diff| 2.97)
- pair__shots-0__seed-0: logits differ (hfad max |diff| 1.39; hassan max |diff| 2.11; paksign max |diff| 1.96)
- pair__shots-0__seed-1: logits differ (hfad max |diff| 1.14; hassan max |diff| 1.6; paksign max |diff| 1.43)
- pair__shots-0__seed-2: logits differ (hfad max |diff| 1.88; hassan max |diff| 2.3; paksign max |diff| 1.68)
- pair__shots-0__seed-3: logits differ (hfad max |diff| 1.19; hassan max |diff| 1.55; paksign max |diff| 1.25)
- pair__shots-0__seed-4: logits differ (hfad max |diff| 1.1; hassan max |diff| 1.76; paksign max |diff| 1.5)
- pair__shots-0__seed-5: logits differ (hfad max |diff| 1.47; hassan max |diff| 1.74; paksign max |diff| 1.37)
- STOP (logits differ and): ctrl__shots-2__seed-0: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): ctrl__shots-2__seed-1: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): ctrl__shots-2__seed-2: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): ctrl__shots-2__seed-3: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): ctrl__shots-2__seed-4: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): ctrl__shots-2__seed-5: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-0: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-1: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-2: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-3: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-4: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): dup__shots-2__seed-5: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-0: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-1: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-2: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-3: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-4: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc
- STOP (logits differ and): pair__shots-0__seed-5: data hash 57a32170c679 vs the reference's 8f9ea3ffc3cc

**STOPPED: a reproduction gate failed on a list hash, a setting or the code (plan §9).**
