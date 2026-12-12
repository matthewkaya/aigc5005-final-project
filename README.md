# Agentsfer document routing capstone

An academic feasibility prototype for local business-document classification. The system consumes extracted English text and predicts one of eight operational document types. It does not perform OCR or automatically route files.

## Scope and status

See [SCOPE.md](SCOPE.md) for the approved data scope, risks, targets, and team ownership. The dataset is pinned to `AyoubChLin/Company-document-dataset-v2` revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`, with English-only target quotas of 6,000 train, 1,200 validation, and 800 test records. The official issuer-held-out splits are preserved; test data is reserved for final evaluation. The full subset, models, and public Space have **not** been created yet.

The pinned Hub metadata lists 13 document-type configurations and 32 columns for document-text configurations. In a bounded sample of 800 selected-category records per train and validation split, all sampled text fields were non-empty; no duplicate IDs or exact duplicate texts were found within either sample, and sampled issuers did not overlap. Train sample language counts were 502 English/298 French; validation was 771 English/29 French. These are sample observations only, not corpus-wide measurements.

## Project structure

```text
agentsfer/
    __init__.py
    contracts.py
    models/
        __init__.py
        pretrained.py
    predictor.py
configs/
    base.yaml
tests/
registry/       # versioned model artifacts, metadata, and model cards
reports/        # tracked reports and aggregate results; no raw documents
app.py          # Gradio entry point; loads the selected registry version
```

## Environment

Create the pinned Python 3.12.15 Conda environment:

```bash
conda env create -f environment.yml
conda activate agentsfer
```

Run the shared-contract checks and lint:

```bash
pytest
ruff check .
```

For validation-only development, run the local quality checks above. The test
suite uses synthetic records and injected adapters, so it does not download
datasets, train project models, read held-out test data, or call paid services.
The training command (`python -m agentsfer.train`) is not a validation-only
command: it loads the configured training data and adapters and runs final
evaluation on the reserved test split. Do not use it during development or CI.

Runtime Python packages are pinned in `requirements.txt`; development tools are pinned in `requirements-dev.txt`. `environment.yml` pins Python and pip from conda-forge. PyTorch is pinned to the official CPU wheel index so the environment does not install CUDA dependencies.

The pinned Python 3.12 wheel metadata was checked for Linux x86_64 and aarch64 (glibc 2.28+), Windows x86_64, and macOS arm64 12+. On Linux and Windows the requirement selects `torch==2.9.1+cpu`; macOS arm64 selects the standard PyPI `torch==2.9.1` wheel and must use CPU inference. PyPI/PyTorch wheel listings support those combinations, but cross-platform installations were not run; only the project's Python 3.12.15 Linux x86_64 Conda environment has been validated. macOS Intel, Windows ARM64, older Linux glibc, and other Python versions are unsupported/unverified.

## Configuration

`agentsfer.config.load_config()` loads the typed settings from `configs/base.yaml` and validates the pinned dataset revision, eight official categories, positive per-split quotas, text-only model inputs, issuer-held-out split policy, reserved test set, privacy settings, and evaluation limits. The loader raises `ConfigurationError` with the relevant configuration path when a value is invalid. Configuration values can be overridden without editing YAML using `AGENTSFER__SECTION__KEY` environment variables; nested mapping keys add another `__`, and list values are comma-separated. For example, `AGENTSFER__PROJECT__RANDOM_SEED=73` and `AGENTSFER__DATASET__TARGET_ROWS_PER_CATEGORY__TRAIN=700`. No credential or secret settings are defined.

`agentsfer.tracking.ExperimentTracker` stores one JSON record per run and refreshes `reports/results.csv`. It records aggregate training/validation metrics, run state, timing, seeds, and data/config fingerprints; it rejects sensitive metadata keys and text-like values and stores only exception types for failures. Test metrics require an explicit final-selection flag. Run identifiers and metadata exclude document text, personal information, credentials, and other user-derived payloads.

`agentsfer.registry.VersionedModelRegistry` writes immutable sequential versions under `registry/` as `v0001`, `v0002`, and so on. Classical single-file artifacts and multi-file Hugging Face bundles are supported. Every bundle has JSON metadata and a SHA-256 manifest; `load_verified(version, deserializer)` verifies every file before invoking the deserializer. The version directory is marked read-only after it is renamed into place, because macOS refuses to rename a directory that is already read-only. Model loads require explicit version selection. The default 90 MiB limit applies to local Git-tracked bundles, leaving headroom below GitHub's per-file limit; this is suitable for the planned classical artifacts but may exclude larger local models. Large Hugging Face models use `register_external_huggingface()` with an immutable Hub commit and expected per-file SHA-256/size metadata; `load_external_verified()` verifies resolved bytes before deserialization. Registry storage is enabled in `configs/base.yaml`, and `.gitignore` permits supported model artifact extensions under `registry/`. Registered artifacts are reviewed before Git tracking.

`agentsfer.card.ModelCardGenerator` creates `registry/model_cards/vNNNN.md` from checksum-verified registry metadata and the matching successful JSON experiment record. Cards include intended use, model, data, results, and limits; absent results are labeled “Not recorded.” Existing cards are never replaced, and the versioned registry files remain unchanged.

## Training and evaluation integration

Training is validation-only by default. The data provider returns train and validation `DatasetSplit`s, a stable `dataset_fingerprint`, and a lazy `load_test() -> DatasetSplit` callback. Validation-only execution never calls that callback.

The training command without a mode flag now has the same validation-only behavior. Use `--end-to-end` for a one-command validation and authorized final evaluation.

```bash
python -m agentsfer.train --config configs/base.yaml --campaign-id development-01 --validation-only
```

The command trains each configured candidate and seed, records its run, registers the artifact, generates a model card, and writes a frozen selection to `reports/campaigns/development-01.json`. Selection evidence is checked against successful tracker records, the current dataset and configuration fingerprints, all configured candidates and seeds, registry manifests, and cards. A manually supplied selection file is not accepted.

Final evaluation is a separate, explicit operation. It reloads only the pinned train and validation partitions to verify the development fingerprint and split exclusions; it does not fit models or rerun candidate experiments. It verifies the frozen selection against stored evidence, loads the exact selected artifact, verifies its integrity, and then invokes the lazy test loader:

```bash
python -m agentsfer.train --config configs/base.yaml --campaign-id development-01 --final-evaluation
```

For a one-command reproducibility run, `--end-to-end` performs validation training and then uses the same frozen-selection and held-out gate:

```bash
python -m agentsfer.train --config configs/base.yaml --campaign-id feasibility-run-01 --end-to-end
```

Treat `--final-evaluation` and `--end-to-end` as authorization to access the held-out subset. Do not use them during development or CI. The gate identity is computed before test acquisition from the pinned repository and revision, official test partition, categories, language, fixed sampling seed and policy version, issuer-split policy, and per-category quota. Once acquired, a redacted test-manifest fingerprint is recorded. Evaluation attempts move through `AUTHORIZED`, `IN_PROGRESS`, and a terminal `COMPLETED`, `FAILED_PRE_ACCESS`, or `FAILED_AFTER_ACCESS` state. A failure before the test loader starts can be retried through a new audited attempt; once acquisition begins, the gate fails closed. Completed evidence is not overwritten. `reports/final_evaluations/` holds the identity-keyed attempt ledger. `reports/final.json` remains keyed by campaign ID and includes all candidate/seed validation metrics, the frozen selection, and the relative campaign path and checksum.

The data loader checks normalized exact-text hashes across train, validation, and held-out records before returning the held-out split to prediction. This detects exact duplicates despite different document IDs or issuers. It does not detect near duplicates or prove source/template independence; see `DATA.md` for the existing assessment and limits.

This gate protects one local report directory. It cannot prevent reuse after deletion or relocation of the ledger, on another machine or repository clone, or by intentionally changing identity-defining sampling policy. Its checksums detect accidental corruption; they are not signatures against someone who can rewrite the local evidence. Keep the configured test policy fixed, use one authorized evaluation workspace, and preserve its `reports/final_evaluations/` state. For an interrupted or failed attempt after possible access, preserve the ledger and lock, inspect the recorded identity, stage, and manifest fingerprint without reopening test records, then obtain documented instructor or project-lead review before deciding any next step. Do not delete or reset the gate or describe a later evaluation as the untouched first evaluation. A stale lock or interrupted `IN_PROGRESS` record has no reset or force option.

If a card-generation step fails after an experiment has succeeded and its artifact has been registered, the campaign remains incomplete and cannot be selected. Recover existing cards without retraining with:

```bash
python -m agentsfer.train --config configs/base.yaml --campaign-id development-01 --recover-cards
```

Recovery verifies the successful run and registered artifact from campaign, tracker, and registry evidence without reacquiring development or held-out data. It preserves existing valid cards and freezes selection only when every configured candidate and seed has complete evidence. If training is interrupted, the `running` campaign is not resumable or selectable. Preserve its tracker records and registry artifacts for audit, then start a new validation-only campaign with a new ID; the new campaign reruns every configured candidate and seed. Do not edit the interrupted campaign to make it appear complete.

If evaluation completed and the identity ledger contains its metrics but writing `reports/final.json` failed, restore the report entry from the completed ledger without loading test data or evaluating again:

```bash
python -m agentsfer.train --config configs/base.yaml --recover-final-report
```

This command refuses to reset an incomplete or failed evaluation. If an attempt is `IN_PROGRESS`, `FAILED_AFTER_ACCESS`, or has a stale lock, stop and preserve the evidence for manual review; do not retry evaluation or remove the gate state as if the test were untouched.

Ibrahim's `agentsfer.classical.build_adapter(model_id, config) -> TrainingAdapter` provides `majority_class`, `tfidf_logistic_regression`, and `tfidf_linear_svm`. Stebin's `agentsfer.models.pretrained.build_adapter(model_id, config) -> TrainingAdapter` provides `lightweight_huggingface`. Each adapter exposes `model_id`, `artifact_type`, `create_model(seed) -> TextClassifier`, `hyperparameters(seed) -> Mapping`, `model_settings(seed) -> Mapping`, `save_artifacts(model, directory)`, and `deserialize_model(verified_artifact: Path) -> TextClassifier`. Local classical or HF artifacts return `Mapping[str, str | Path]` and use `artifact_type` `classical` or `huggingface`. For large Hub-hosted models, Stebin returns `ExternalHubArtifact(repo_id, revision, files)` with a pinned 40-character commit and each required path's SHA-256 and size, sets `artifact_type` to `huggingface_external`, and implements `resolve_external_artifact(repo_id, revision, files) -> Path`. The resolver targets that exact revision using a cache and selected file patterns; the registry verifies bytes before `deserialize_model`. Weight bytes are not copied into the Git registry. Pretrained base-model and tokenizer IDs/revisions are recorded in hyperparameters or model settings, and the registered fine-tuned artifact version and external revision are linked to each tracked run. The classifier implements the shared `TextClassifier` contract: seeded `fit(training, validation, seed)` and `predict(text) -> Prediction`. Missing providers produce an owner-specific integration error; tests inject synthetic adapters and never download or train project models.

The orchestrator selects by mean validation Macro F1, applies the effective-tie tolerance, then uses validation p95 latency and model ID. It freezes the representative registry version and run ID from tracked evidence. `reports/results.csv` indexes runs. The final evaluator loads only that selected model; final metrics do not feed selection. Validation results and error summaries contain labels and short hashed document identifiers, never document text or raw IDs.

## Metrics

Metric names determine validation semantics across contracts, tracking, registry, and cards. Classification scores (`accuracy`, precision/recall/F1 variants, AUC, sensitivity, specificity) are fractions in `[0, 1]`. Loss, latency, duration, elapsed-time, and count/support metrics must be finite and non-negative. Other diagnostic scalars must be finite and may be signed. Metric names include `macro_f1`, `validation_loss`, `latency_per_document_ms`, and `training_duration_seconds`; latency is recorded in milliseconds unless the name says otherwise. Training/validation records reject test metrics; final-test metrics require explicit final-selection confirmation.

## Data and results

[DATA.md](DATA.md) records the verified metadata and bounded sample observations, alongside pending corpus-wide checks. [REPORT.md](REPORT.md) records the evaluation plan and currently pending experimental results.

## Data and model policy

The Hub declares Apache-2.0 for generated documents; source database licenses are listed in the dataset card. Planned acquisition uses pinned Parquet shards, required-column projection, and a cache outside the repository. Raw datasets, secrets, and caches are excluded from Git. Only `file_content` is model input. Test records and scores remain unavailable during development and model selection. Local registry artifacts are limited to 90 MiB per complete bundle and are reviewed before Git tracking.

The primary metric is Macro F1. Validation Macro F1 ≥0.85 is a proposed feasibility target; CPU prediction under five seconds per document is an acceptance limit. Neither has been measured. The final selected model is evaluated once on the reserved test split. The planned error analysis covers at least 10 incorrect validation predictions when available and reports at least two evidence-backed findings.

## Public demo

The planned deployment is a public Hugging Face Gradio Space with local CPU inference. Its repository configuration includes `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, and `app_file: app.py`; the target hardware is CPU Basic and any Hub model is pinned to an immutable revision. The app policy excludes persistence and logging of submitted text and includes a warning against confidential uploads. Dependencies must remain compatible with the CPU build. Hugging Face currently lists CPU Basic at no hourly compute charge but requires an eligible paid plan to create a new Gradio/Docker Space; account eligibility remains unverified. No Space or deployment has been created.

## Pretrained model and local app

Stebin George owns `agentsfer/models/pretrained.py`, `agentsfer/predictor.py`, and `app.py`. The `lightweight_huggingface` candidate fine-tunes `google/bert_uncased_L-2_H-128_A-2` at commit `30b0a37ccaaa32f332884b96992754e246e48c5f`. The tokenizer uses the same commit. The checkpoint is Apache-2.0 and small enough for a local `huggingface` registry bundle. A new eight-way classification head is trained on CPU for one epoch, with learning rate `5e-5`, batch size 8, and a 128-token limit. Those settings are recorded with each run. They are not a measured validation result, and the held-out test split is not used here.

`app.py` loads only the version in `AGENTSFER_MODEL_VERSION`. It does not substitute another version. `AGENTSFER_REGISTRY_DIRECTORY` selects the registry root. The page warns against confidential documents, and submitted text is neither logged nor stored. A missing version, a failed integrity check, an empty document, and an over-long document return a short message.

```bash
AGENTSFER_MODEL_VERSION=v0001 AGENTSFER_REGISTRY_DIRECTORY=registry python app.py
```

No trained project model is registered yet, and no public Space has been created. Fixture tests are not evidence of validation performance.
