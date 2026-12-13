# Revised seven-category held-out evaluation

## Protocol, registered before scoring

- **Protocol ID:** `revised_seven_category_english_test_v1`
- **Protocol identity SHA-256:** `32b07fb4ef2b55b289ee400876fdf0a525f6b71ac447e9e67190f6dcd5904af5`
- **Reason for revision:** the pinned official test split has 5,691 `work_order` rows and zero English rows. The original eight-category attempt is preserved as `FAILED_AFTER_ACCESS` in its original ledger.
- **Dataset:** `AyoubChLin/Company-document-dataset-v2`, revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`, official `test` partition.
- **Covered categories:** `credit_note`, `invoice`, `packing_slip`, `purchase_order`, `quote`, `receipt`, and `shipping_order`.
- **Coverage:** 7 of the classifier's 8 trained categories; `work_order` is omitted and remains an unverified generalization risk.
- **Sample:** 100 English documents per covered category, 700 total; seed 42; existing `sha256_seed_doc_id_v1` deterministic selection policy.
- **Frozen model and selection:** `tfidf_linear_svm`, registry `v0015`, run `a81ba79d-eaea-4b2a-aac8-c5f837afd048`, selected by the unchanged 20-run eight-category validation campaign. No retraining or reselection is part of this protocol.
- **Integrity checks:** verified artifact manifest; verified frozen campaign and development fingerprint; require official test split and exact category quotas; verify issuer and document-ID separation; verify normalized exact-text separation against train and validation before scoring. Text and raw identifiers are not written to reports.
- **Prediction handling:** the model retains all eight output labels. A `work_order` prediction for one of the seven covered true categories is counted as incorrect and appears as an additional confusion-matrix prediction column.
- **Interpretation:** metrics describe performance on the seven covered categories only. They are not a complete eight-category evaluation; no score or generalization claim is made for `work_order`.
- **Prior partial acquisition:** the failed attempt iterated categories in configured order and sampled the same deterministic 100 rows for each of these first seven categories before failing on `work_order`. It produced no test manifest, predictions, or metrics. This revised protocol explicitly records and authorizes scoring that seven-category subset; its independence claim is from train/validation development data, not from the prior acquisition attempt.

## Results

The frozen TF-IDF Linear SVM (`v0015`) classified all 700 held-out English documents correctly across seven of eight categories. Accuracy, Macro F1, macro precision and macro recall were each **1.0**, with zero incorrect predictions and CPU batch-one p95 latency of **3.46795535 ms**. See [the completed report](final.json) and [both attempt ledgers](final_evaluations/).
