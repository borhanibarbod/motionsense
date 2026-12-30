# Evaluation protocol

- Training subjects are separated from the nine official test subjects.
- The development search uses five subject-disjoint stratified folds.
- Nested evaluation uses three outer folds, each with an independent
  three-fold group-aware candidate search. The outer validation groups are
  excluded from the corresponding candidate search. Every preprocessing
  operation is inside the pipeline and fitted solely on fold training rows.
- The candidate set is fixed in code. The macro F1 mean determines ranking;
  ties are resolved alphabetically. The search is finite rather than an
  exhaustive optimization of each model family.
- The overall winner and highest-ranking PCA candidate are selected using
  the development folds before evaluating the official test labels. The
  compressed model still needs the full 561-element input. The original
  coursework had explored the official test set, so test results here
  cannot be treated as a previously unseen external validation cohort.
- Nested out-of-fold metrics are pooled across training rows. Per-subject
  metrics expose differences hidden by pooled averages.
- Inference timings use 200 individual training vectors after warm-up,
  in one process including transformations. Fit timing excludes CV,
  serialization and data loading. Times are environment-dependent.
- Artifact size is measured from compressed joblib files. These are
  trusted local artifacts, not a safe format for arbitrary uploads.
- The sample endpoint serves predetermined windows from the official test
  partition. These illustrative samples are not a separate evaluation set.
