# Stage 1 gate: local re-scoring of the saved ctrl models vs the Kaggle run's saved logits

Required (plan §4): max |diff| <= 0.0 on hfad and hassan for all 6 models. Result: **FAIL**.

| run | test | clips | same clips | max abs diff | top-1 agreement | exact |
|---|---|---|---|---|---|---|
| ctrl__shots-2__seed-0 | hfad | 100 | True | 0.132 | 1.000 | False |
| ctrl__shots-2__seed-0 | hassan | 41 | True | 0.174 | 0.976 | False |
| ctrl__shots-2__seed-1 | hfad | 100 | True | 0.0771 | 1.000 | False |
| ctrl__shots-2__seed-1 | hassan | 41 | True | 0.191 | 1.000 | False |
| ctrl__shots-2__seed-2 | hfad | 100 | True | 0.0828 | 1.000 | False |
| ctrl__shots-2__seed-2 | hassan | 41 | True | 0.108 | 1.000 | False |
| ctrl__shots-2__seed-3 | hfad | 100 | True | 0.147 | 1.000 | False |
| ctrl__shots-2__seed-3 | hassan | 41 | True | 0.156 | 1.000 | False |
| ctrl__shots-2__seed-4 | hfad | 100 | True | 0.172 | 1.000 | False |
| ctrl__shots-2__seed-4 | hassan | 41 | True | 0.223 | 0.976 | False |
| ctrl__shots-2__seed-5 | hfad | 100 | True | 0.211 | 1.000 | False |
| ctrl__shots-2__seed-5 | hassan | 41 | True | 0.403 | 1.000 | False |
