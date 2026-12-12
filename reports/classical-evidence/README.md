# Phase 23 classical evidence inventory

**Audit status:** PARTIALLY COMPLETE — historical results remain reported, not independently verified.

This inventory records what was available in the repository checkout at the Phase 23 audit. It is an evidence reference, not a run log, a campaign, a model card, or authorization for model selection or held-out evaluation. No run identifiers, timestamps, per-seed results, artifacts, or missing measurements have been reconstructed.

## Inventory

The tracked `reports/` and `registry/` directories contained only their `.gitkeep` files. There was no `reports/results.csv`, experiment JSON, campaign, final evaluation, model card, registry version, or classical analysis output. The project documentation refers to a local classical experiment directory but gives no path that is accessible in this Codespace. The accessible `/workspaces` project listing contained the repository and Codespaces support directories only; unrelated personal directories were not searched.

| Evidence item | Documentation claim | Evidence available in this checkout | Status |
|---|---|---|---|
| Historical classical runs | 3 models × 5 training seeds = 15 completed validation runs | Aggregate statements in `DATA.md` and `REPORT.md`; no run-level records | REPORTED; 15 MISSING; 0 located; 0 historically verified |
| Development sample | 6,000 train, 1,200 validation, 8 classes; quotas 750/150 per class; sampling seed 42 | Documentation and the configured sampling policy; no sampled-record manifest or data cache | REPORTED; not reproduced |
| Development fingerprint | `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84` | Documentation only; no source manifest from which to recompute it | REPORTED; not independently verified |
| Title masking | Header and full-text phrase masking; 1,269 and 3,361 occurrences removed; 1,200 validation documents affected per condition | Summary in `DATA.md`; no masking implementation, transformation manifest, or outputs | REPORTED; not verified |
| Confidence and difficult cases | Score/margin summaries, ten challenging cases/model, ten largest score drops/model, invoice-versus-quote ambiguity | Aggregate narrative and tables in `DATA.md`; no row-level analysis file | REPORTED; not verified |
| Dataset quality and leakage | Quota, field, label, ID, issuer, exact-text, near-duplicate, source/template assessments | Aggregate tables and descriptions in `DATA.md`; no manifests or diagnostic outputs | REPORTED; not reproduced |
| Environment and provenance | Original commands, dependency versions, execution environment, source revision | Not present for the historical runs | MISSING |
| Artifacts | Classical model bytes, file hashes, registry metadata | No historical artifacts or registry versions in the checkout | MISSING; no artifact was registered |

No historical record was available to classify as inconsistent. This means **0 inconsistent records were observed**, not that the claims have been cleared of conflicts. There are no individual historical runs against which to check duplicate IDs, seeds, metrics, fingerprints, code revisions, or timestamps.

## Reported result summary

The following table transcribes aggregate claims from `DATA.md` and `REPORT.md`. The same fixed validation split and five-seed list are reported for each model. These are not reconstructed run rows.

| Experiment | Seed | Reported metric | Verified metric | Evidence source | Verification status |
|---|---|---|---|---|---|
| Majority class | Aggregate over 17, 42, 73, 101, 2025; no per-seed values available | Accuracy 0.1250 ± 0.0000; Macro F1 0.027778 ± 0.0000 | Conditional arithmetic only: accuracy 0.125 and Macro F1 1/36 if validation has 150 examples in each of eight classes and the fitted training labels tie as documented. No historical run metric verified. | `DATA.md`, “Classical development experiment summary”; `REPORT.md`, “Classical development results”; `agentsfer/classical.py` majority tie-break | REPORTED; conditional consistency check |
| TF-IDF Logistic Regression | Aggregate over 17, 42, 73, 101, 2025; no per-seed values available | Accuracy 1.0000 ± 0.0000; Macro F1 1.0000 ± 0.0000 | None; historical run records and predictions are unavailable. | `DATA.md`, “Classical development experiment summary”; `REPORT.md`, “Classical development results” | REPORTED; per-seed metrics and runs MISSING |
| TF-IDF Linear SVM | Aggregate over 17, 42, 73, 101, 2025; no per-seed values available | Accuracy 1.0000 ± 0.0000; Macro F1 1.0000 ± 0.0000 | None; historical run records and predictions are unavailable. | `DATA.md`, “Classical development experiment summary”; `REPORT.md`, “Classical development results” | REPORTED; per-seed metrics and runs MISSING |

The majority result is a conditional arithmetic check, not confirmation that the historical experiment ran or that its claimed input data matched the documented quota. The perfect TF-IDF metrics cannot be checked without run-level predictions/metrics and the exact validation data. No per-seed results have been inferred from means or standard deviations.

## Implementation review

The reviewed implementation remains Ibrahim Gebrel's existing implementation; it was not replaced or modified for this audit.

- `agentsfer/classical.py` implements a deterministic majority baseline, TF-IDF Logistic Regression, and TF-IDF Linear SVM. The majority model learns frequencies from training labels and resolves ties lexicographically. Logistic Regression emits `predict_proba` scores. Linear SVM emits a softmax transform of its decision function to meet the normalized-score contract; these are not calibrated probabilities.
- `agentsfer/features.py` defines word TF-IDF with lowercasing, Unicode accent stripping, unigrams and bigrams, `max_features=50000`, sublinear term frequency, smoothed IDF, and L2 normalization. The vectorizer is inside each model pipeline, so it is fitted by `Pipeline.fit` on training text only.
- Each classical `fit` method extracts text and labels only from `training`; the `validation` argument is not used for fitting. Training and validation evaluation are separate in `agentsfer/train.py` / `agentsfer/evaluate.py`. This confirms the current code boundary, not the behavior of an unavailable historical script.
- The adapters record model IDs, seed, hyperparameters, score semantics, and `joblib` serialization settings. Logistic Regression and SVM receive the supplied seed as `random_state`; the majority baseline is deterministic and does not use it. The fit path uses `seed_everything` for the configured reproducibility policy.
- `agentsfer/data.py` pins the source repository/revision, selects English documents deterministically by SHA-256 rank, computes a train/validation fingerprint from record metadata and text hashes, and defers the test loader. It checks issuer, ID, and normalized exact-text overlap in current code. These code paths do not reproduce the documented dataset or its reported near-duplicate/source-template analyses.
- `agentsfer/tracking.py` creates new UUID run records with current timestamps and marks a run succeeded only after completion. `agentsfer/registry.py` binds a registered artifact to a tracked run and dataset fingerprint. `agentsfer/campaign.py` requires the complete configured candidate/seed set, successful tracker records, verified registry metadata/artifacts, and completed cards before it freezes selection. Historical summaries cannot be made into successful new runs by filling this schema with invented IDs or timestamps.

No historical artifacts were deserialized. The existing joblib loader is appropriate only after trusted provenance and registry integrity verification; no untrusted artifact should be loaded to conduct this handoff.

## Interpretation of the analysis

`DATA.md` reports that seven of eight category names appeared in every validation document's first 300 characters, that full-text masking retained perfect TF-IDF validation accuracy/Macro F1, and that category phrase masking lowered mean true-class scores without changing predictions. The documentation describes masking as label-independent and covering category names, variants, and quotation terms. No original transformation code or output is available to verify term coverage, boundary handling, or consistent application across examples. Treat the ablation as REPORTED until that material is supplied.

The result, if verified, would support robustness to the specific tested masking transformation on this fixed synthetic validation sample. It would not establish generalization to unseen issuers, unseen document templates, source systems, or real commercial documents. The documented source overlap, recurring template attributes, and near-duplicate similarity remain relevant limitations.

The code confirms score semantics: Logistic Regression exposes model probabilities without additional calibration; Linear SVM scores are softmax-transformed decision scores and are uncalibrated; the majority model reports empirical class frequencies. None should be presented as verified real-world confidence probabilities. The documentation reports zero validation errors for both TF-IDF models and invoice-versus-quote ambiguity among challenging **correct** cases. Those cases are not misclassifications. The historical error and score analyses are still unverified because their underlying outputs are missing.

## Safe evidence integration boundary

Keep historical development evidence in this reference area as a clearly labeled evidence bundle. Do not add it to `reports/results.csv`, experiment JSON, `reports/campaigns/`, final evaluation records, model cards, or the registry. Do not mark it as a successful current training run or use it to complete the Phase 21 campaign. A future reproducible classical campaign must create new records through the existing workflow and remain distinguishable from imported historical material. Final model selection and held-out evaluation remain gated by the existing campaign and selection checks.

Historical model artifacts are not required to verify aggregate claims. Do not register or deserialize them unless their original bytes, checksums, provenance, compatibility, and trustworthiness can first be reviewed.

## Ibrahim handoff checklist

Please preserve original files and timestamps. Send a read-only copy for review; do not edit old records to fit the current tracker schema. For each file, state whether it is safe for public release or should remain private.

### Mandatory evidence

1. **One original record per run, all 15 runs.** JSON Lines or JSON, with the original run ID and start/end timestamps (or an explicit `not recorded` value), model ID, training seed, validation split, status, metrics actually measured, and experiment owner. Do not invent missing fields.
2. **Per-run provenance.** Dataset repository and immutable revision; train/validation sampling seed and quotas; the original dataset fingerprint and fingerprint method/version; a checksum for the original manifest or evidence file; exact model hyperparameters and feature settings; original source code revision and any uncommitted source diff; original command line; Python, OS, and relevant package versions; and execution environment details needed to interpret determinism.
3. **Metric source.** The original per-run metric output for accuracy and Macro F1, plus any other metrics that were actually computed. If only aggregate metrics were retained, provide the original aggregate file and state that per-run values are unavailable. Do not fill absent precision, recall, duration, latency, confusion matrices, or per-class results with estimates.
4. **Aggregate calculation.** The original summary for the three models, the exact run IDs included in each aggregate, aggregation method, and a small script or clear calculation that recomputes each reported mean and standard deviation from available runs.
5. **Dataset and analysis provenance.** Sanitized train/validation manifest metadata sufficient to check the documented fingerprint and split/quota counts, plus the original title-masking method/configuration and aggregate output; confidence/challenging-case aggregate outputs; and data-quality/leakage diagnostic method and aggregate outputs.
6. **Checksums and conflicts.** SHA-256 checksums for each supplied evidence file and any original model artifact that is proposed for review. Include all alternate/conflicting copies you know about and explain which copy was used for the published summary; do not discard or overwrite them.

### Optional supporting evidence

- Sanitized console logs, environment lock/`pip freeze` output, CI or notebook outputs, and aggregate per-category tables, if they add provenance and contain no restricted content.
- Historical model artifacts only if needed for a specific compatibility question. They are not needed for evidence-reference integration and must not be opened with joblib/pickle during initial review.
- Private source data or row-level analysis only through an approved private review path if aggregate files cannot resolve a specific check. Do not add private records to Git.

### Public/private boundary

Suitable public evidence may include model IDs, seeds, pinned dataset repository/revision, aggregate sample counts, documented metric summaries, configuration/hyperparameter values, code revision, package versions, commands, and checksums of sanitized evidence files. Share the dataset fingerprint only as an aggregate identifier; do not publish a record-level manifest unless it has been reviewed for identifiers and source-license restrictions.

Keep raw document contents, examples, document IDs, issuer/company identifiers, restricted dataset rows, private per-example predictions, credentials/tokens, personal information, and machine-specific absolute paths private. Do not include large model binaries in the repository.

### Verification after receipt

The reviewer will preserve the supplied originals, scan public candidates for sensitive content, validate schemas and metric ranges, check duplicate/conflicting run IDs, compare model/seed/revision/configuration/fingerprint/code/environment metadata across each run, recompute only aggregates supported by actual records, and compare results to the documentation. A dataset fingerprint can be recomputed only from the exact permitted manifest/input used by its documented method; no raw document text will be committed. Title masking and leakage claims will be checked against their method and aggregate outputs. Any supplied artifact bytes will be checksum-verified without deserialization unless a later, separately justified trusted review requires loading.

Verified historical evidence will remain labeled historical development evidence. It will not count as a newly executed run, complete a unified campaign, select a final model, or authorize held-out data access.
