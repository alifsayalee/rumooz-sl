"""PSL sentence model from stitched signs, stage A (docs/ml/PSL_SENTENCE_PLAN.md v2).

Modules:
  schema    every file name, column and field name the code expects (adapt here only)
  features  points used, missing rule, geometry, 25 fps resampling, feature vector (numpy)
  pack      the one-file point pack (format, reader) (numpy)
  folds     leave-one-person-out folds, forbidden-file guard, banned-sequence guard (numpy)
  compose   cutting, joining, who-signs rule, augmentation, arm recipes W / R / S (numpy)
  ctc       greedy CTC collapse (pure python)
  scoring   strict / lenient WER, reference lines, paired bootstrap, decision rules (numpy)
  model     Transformer encoder + CTC head + reconstruction head (torch)
"""
