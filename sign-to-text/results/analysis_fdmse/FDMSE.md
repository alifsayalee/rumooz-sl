# FDMSE plan: results (docs/ml/FDMSE_PRETRAIN_PLAN.md)

Grid: `results\kaggle_alifsayali_rumooz-fdmse-ft\results\fdmse_grid`. Metrics are % (MRR x 100); seeds 0-2 averaged per clip; PakSign cell-weighted.

## Reproduction check (re-run J vs saved J)

- paksign_top1: 20.4 (saved J 20.4)
- hfad_top1: 44.3 (saved J 44.3)

## Levels

| arm | paksign mrr all | paksign top1 all | paksign top5 all | paksign t11 all | hfad top1 all | hfad top1 clean | hfad mrr all | hassan top1 all | hassan top1 clean | hassan mrr all |
|---|---|---|---|---|---|---|---|---|---|---|
| J | 29.5 | 20.4 | 38.2 | 39.0 | 44.3 | 64.6 | 52.7 | 35.0 | 61.1 | 45.6 |
| J-s1 | 27.3 | 19.8 | 34.3 | 33.6 | 43.3 | 65.3 | 52.9 | 35.8 | 66.7 | 45.7 |
| J2 | 18.6 | 10.2 | 24.2 | 29.8 | 46.0 | 66.0 | 54.8 | 34.1 | 61.1 | 44.7 |
| J2-s1 | 14.5 | 7.8 | 17.7 | 30.9 | 45.3 | 68.1 | 53.6 | 34.1 | 63.0 | 43.4 |
| A120 | 22.7 | 12.5 | 32.1 | 40.4 | 41.0 | 63.2 | 49.7 | 20.3 | 37.0 | 31.3 |
| asl | 19.8 | 13.0 | 23.3 | 31.5 | 37.3 | 56.2 | 47.1 | 25.2 | 51.9 | 37.4 |
| J-noaug | 28.9 | 18.9 | 36.5 | 42.5 | 42.7 | 63.2 | 51.3 | 22.8 | 42.6 | 33.9 |

## Q1: does FDMSE in pretraining help? (primary: PakSign MRR, J2-bar - J-bar)

- d = **-11.86** points; per signer P1 -13.66, P2 -10.50, P3 -10.34, P4 -8.95, P5 -15.84 (0 of 5 above 0)
- SE_boot 5.48, run noise sigma 2.29 -> SE 5.94; threshold 1.645 x SE = 9.77
- **Decision: HURT**

## Q2: seed noise (same recipe, another pretraining seed)

| metric | J - J-s1 | J2 - J2-s1 | sigma |
|---|---|---|---|
| paksign mrr all | +2.18 | +4.04 | 2.29 |
| paksign top1 all | +0.61 | +2.42 | 1.25 |
| paksign top5 all | +3.88 | +6.55 | 3.80 |
| paksign t11 all | +5.45 | -1.09 | 2.78 |
| hfad top1 all | +1.00 | +0.67 | 0.60 |
| hfad top1 clean | -0.69 | -2.08 | 1.10 |
| hfad mrr all | -0.12 | +1.22 | 0.61 |
| hassan top1 all | -0.81 | +0.00 | 0.41 |
| hassan top1 clean | -5.56 | -1.85 | 2.93 |
| hassan mrr all | -0.11 | +1.26 | 0.63 |

Earlier J - asl_stgcn_C gaps at 2 shots (FINDINGS_J.md): HFAD all top-1 +7.0, Hassan all top-1 +9.8.

## Q3: attribution (secondary, descriptive)

| contrast | what it isolates | test | difference | threshold | reading |
|---|---|---|---|---|---|
| J-bar - A120 | INCLUDE data at J's recipe (+ 2nd head, 13% more items) | paksign MRR | +5.73 | 9.44 | within noise |
| J-bar - A120 | INCLUDE data at J's recipe (+ 2nd head, 13% more items) | hfad MRR | +3.12 | 4.19 | within noise |
| J-bar - A120 | INCLUDE data at J's recipe (+ 2nd head, 13% more items) | hassan MRR | +14.32 | 8.10 | attributable |
| A120 - asl | augmentation + weight decay + full 120-epoch schedule | paksign MRR | +2.93 | 11.45 | within noise |
| A120 - asl | augmentation + weight decay + full 120-epoch schedule | hfad MRR | +2.54 | 3.30 | within noise |
| A120 - asl | augmentation + weight decay + full 120-epoch schedule | hassan MRR | -6.12 | 7.10 | within noise |
| J - J-noaug | augmentation + weight decay, with INCLUDE | paksign MRR | +0.63 | 10.50 | within noise |
| J - J-noaug | augmentation + weight decay, with INCLUDE | hfad MRR | +1.41 | 4.21 | within noise |
| J - J-noaug | augmentation + weight decay, with INCLUDE | hassan MRR | +11.70 | 8.02 | attributable |

## Product rule

- hfad all top-1: J2-bar - J-bar +1.83 (harm threshold -4.11)
- hassan all top-1: J2-bar - J-bar -1.22 (harm threshold -7.11)
- **J stays the product candidate**
