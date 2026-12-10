# Agentsfer document routing capstone

An academic feasibility prototype for local business-document classification. The system consumes extracted English text and predicts one of eight operational document types. It does not perform OCR or automatically route files.

## Scope and status

See [SCOPE.md](SCOPE.md) for the approved data scope, risks, targets, and team ownership. The dataset is pinned to `AyoubChLin/Company-document-dataset-v2` revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`, with English-only target quotas of 6,000 train, 1,200 validation, and 800 test records. The official issuer-held-out splits are preserved; test data is reserved for final evaluation. The full subset, models, and public Space have **not** been created yet.

Phase 2 verified public Hub metadata for 13 document-type configurations and a 32-column schema. In a bounded sample of 800 selected-category records per train and validation split, all sampled text fields were non-empty; no duplicate IDs or exact duplicate texts were found within either sample, and sampled issuers did not overlap. Train sample language counts were 502 English/298 French; validation was 771 English/29 French. These are sample observations only, not corpus-wide measurements.

## Project structure

```text
agentsfer/
    __init__.py
    contracts.py
    models/
        __init__.py
configs/
    base.yaml
tests/
registry/       # versioned model artifacts, metadata, and model cards
reports/        # tracked reports and aggregate results; no raw documents
app.py          # public Hugging Face Space entry point (planned)
```

## Environment

Create the Python 3.12 Conda environment (CPU-only PyTorch wheel):

```bash
conda env create -f environment.yml
conda activate agentsfer
```

Run the shared-contract checks and lint:

```bash
pytest
ruff check .
```

Runtime Python packages are pinned in `requirements.txt`; development tools are pinned in `requirements-dev.txt`. `environment.yml` pins Python and pip from conda-forge. PyTorch is pinned to the official CPU wheel index so the environment does not install CUDA dependencies.

## Configuration

`agentsfer.config.load_config()` loads the typed settings from `configs/base.yaml` and validates the pinned dataset revision, eight official categories, positive per-split quotas, text-only model inputs, issuer-held-out split policy, reserved test set, privacy settings, and evaluation limits. The loader raises `ConfigurationError` with the relevant configuration path when a value is invalid. Configuration values can be overridden without editing YAML using `AGENTSFER__SECTION__KEY` environment variables; nested mapping keys add another `__`, and list values are comma-separated. For example, `AGENTSFER__PROJECT__RANDOM_SEED=73` and `AGENTSFER__DATASET__TARGET_ROWS_PER_CATEGORY__TRAIN=700`. No credential or secret settings are defined.

`agentsfer.tracking.ExperimentTracker` stores one JSON record per run and refreshes `reports/results.csv`. It records aggregate training/validation metrics, run state, timing, seeds, and data/config fingerprints; it rejects sensitive metadata keys and text-like values and stores only exception types for failures. Test metrics require an explicit final-selection flag. Do not put user-derived values in model identifiers, fingerprints, hyperparameters, or library metadata.

`agentsfer.registry.VersionedModelRegistry` writes immutable sequential versions under `registry/` as `v0001`, `v0002`, and so on. Classical single-file artifacts and multi-file Hugging Face bundles are supported. Every bundle has JSON metadata and a SHA-256 manifest; `load_verified(version, deserializer)` verifies every file before invoking the deserializer. Always select a version explicitly. The default total bundle limit is 90 MiB to stay below common repository file limits. Registry artifact storage is enabled in `configs/base.yaml`; keep generated artifacts within this limit and review them before adding them to Git.

`agentsfer.card.ModelCardGenerator` creates `registry/model_cards/vNNNN.md` from checksum-verified registry metadata and the matching successful JSON experiment record. Cards include intended use, model, data, results, and limits; absent results are labeled “Not recorded.” Existing cards are never replaced, and the versioned registry files remain unchanged.

## Data and model policy

The Hub declares Apache-2.0 for the generated documents; source database licenses are listed in the dataset card. Fetch pinned Parquet shards only, project the required columns, and cache outside the repository. Ignore raw datasets, secrets, and caches. Only `file_content` may be used as model input. Do not inspect the test split or use test scores during model development or selection. Registry artifacts are limited to 90 MiB per complete model bundle and must be reviewed before they are added to Git.

The primary metric is Macro F1. Validation Macro F1 ≥0.85 is a proposed feasibility target; CPU prediction under five seconds per document is an acceptance limit. Neither has been measured. The final selected model is evaluated once on the reserved test split. The error report must analyze at least 10 incorrect validation predictions and include at least two evidence-backed findings.

## Public demo

The planned deployment is a public Hugging Face Space with local CPU inference. The demo must not persist or log submitted text and must warn users not to submit confidential documents. Deployment and results will be linked here after they exist.
