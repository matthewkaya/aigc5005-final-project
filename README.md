# Agentsfer Business Document Classification

**AIGC5005 Capstone Feasibility Prototype**

Agentsfer classifies extracted English text into one of eight business-document categories and returns a suggestion for human review. It does not perform OCR, parse PDFs, or automatically route or act on documents. The prototype uses a public synthetic dataset; its reported validation results are not evidence of performance on real business documents.

## Project status

- **Implemented:** typed configuration and shared contracts; pinned dataset acquisition and development sampling; feature preparation; majority and TF-IDF classifiers; a lightweight Hugging Face adapter; experiment tracking; immutable, checksummed model registry; model-card and campaign handling; validation-based selection; held-out evaluation gate; integrity-checked predictor; and Gradio application.
- **Dataset reproducibility verified:** the pinned training/validation pipeline reproduced the 6,000/1,200 development sample and previously reported fingerprint; see [the aggregate verification](reports/dataset_reproducibility.json). No held-out records were accessed.
- **Phase 25–26 campaign complete:** 20 validation runs cover four candidates and five seeds. TF-IDF Linear SVM was frozen as the development selection (`v0015`); see [the comparison evidence](reports/model_comparison.json), campaign record, tracker records, and model cards. Candidate bundles are preserved locally outside Git. No held-out data was accessed.
- **Classical historical evidence reported:** documentation describes 15 validation runs, a title-masked ablation, and confidence/challenging-correct-case analysis. Original run records and analysis outputs are unavailable in this checkout, so those historical results remain unverified and are not imported into the unified campaign tracker. See [the Phase 23 evidence inventory](reports/classical-evidence/README.md).
- **Pending:** one separately authorized final held-out evaluation, production model registration, final feasibility verdict, and application/deployment validation. The held-out subset has not been acquired.

See [SCOPE.md](SCOPE.md) for the feasibility question and criteria, [DATA.md](DATA.md) for data evidence and limits, and [REPORT.md](REPORT.md) for the reproduced campaign, selection, and remaining work.

The original thresholds remain unchanged: five-seed mean validation Macro F1 ≥0.85, final held-out Macro F1 ≥0.85, CPU batch-one p95 below 5 seconds per document, plus data/leakage and error-analysis criteria. The non-baseline candidates met the validation threshold and campaign latency was measured below the limit. The held-out evaluation and representative error review remain pending, so the overall feasibility decision is open.

## Repository structure

```text
.github/workflows/ci.yml       CI checks for pull requests, main, and manual runs
agentsfer/
  campaign.py                  Validation campaign evidence and frozen selection
  card.py                      Registry-backed model cards
  classical.py                 Majority, TF-IDF logistic regression, and linear SVM
  config.py                    Typed YAML and environment configuration
  contracts.py                 Shared data, model, and prediction contracts
  data.py                      Pinned acquisition, sampling, validation, and leakage checks
  evaluate.py                  Validation/final metrics and held-out evaluation gate
  features.py                  Text-only feature preparation
  tracking.py                  Experiment records and results.csv
  registry.py                  Immutable artifact bundles and integrity verification
  predictor.py                 Explicit-version model loading and prediction
  train.py                     Validation, recovery, and final-evaluation CLI
  models/pretrained.py         Lightweight Hugging Face training/inference adapter
app.py                         Gradio application entry point
configs/base.yaml              Dataset, candidate, evaluation, tracking, and registry settings
tests/                         Offline synthetic and integration tests
registry/                       Runtime model versions and model_cards/ (none committed)
reports/                        Runtime experiments/, campaigns/, final_evaluations/,
                                results.csv, and final.json (no raw records)
README.md, SCOPE.md, DATA.md, REPORT.md
environment.yml, requirements*.txt, pyproject.toml
```

Runtime evidence and model bundles are generated under the configured directories. Review them before adding any artifact to Git; raw data, document text, local caches, and credentials must not be committed.

## Environment and dependencies

The project environment is Python 3.12.15. Create it with the pinned environment definition, which installs `requirements-dev.txt` and its runtime requirements:

```bash
conda env create -f environment.yml
conda activate agentsfer
python -m pip check
```

For an already-created `agentsfer` environment that needs the project dependencies, use:

```bash
python -m pip install -r requirements-dev.txt
```

Runtime and development package versions are pinned in `requirements.txt` and `requirements-dev.txt`. PyTorch uses CPU wheels for the supported Linux and Windows Python 3.12 architectures and the CPU-capable PyPI wheel on macOS arm64. Only the existing Python 3.12.15 Linux x86_64 Conda environment has been validated; other listed platforms are based on wheel metadata, not project test runs.

## Configuration

`configs/base.yaml` is loaded and validated by `agentsfer.config.load_config`. Overrides use `AGENTSFER__SECTION__KEY` environment variables; nested fields add another `__`, and list values are comma-separated. For example:

```bash
AGENTSFER__PROJECT__RANDOM_SEED=73
AGENTSFER__DATASET__TARGET_ROWS_PER_CATEGORY__TRAIN=750
```

The checked-in configuration pins dataset repository/revision, the eight categories, English filtering, per-category quotas, training seed policy, candidate models, the Macro F1 selection metric and tolerance, CPU latency criteria, tracker directory, and registry/model-card directories. Application settings are `AGENTSFER_CONFIG`, `AGENTSFER_MODEL_VERSION`, and `AGENTSFER_REGISTRY_DIRECTORY`. The predictor requires an explicit saved model version and does not guess a default.

## Dataset acquisition and development training

The selected source is [`AyoubChLin/Company-document-dataset-v2`](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2), pinned at `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The completed development subset contains 6,000 training and 1,200 validation records: 750 and 150 per category, respectively. Its documented fingerprint is `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`. See [DATA.md](DATA.md) for acquisition evidence, publisher-declared licensing, source-license limitations, and quality assessments.

The validation-only command is the project training workflow. If the pinned development cache is absent, it may access the Hub to acquire training and validation partitions. It never calls the lazy held-out test loader:

```bash
python -m agentsfer.train \
  --config configs/base.yaml \
  --campaign-id development-01 \
  --validation-only
```

This executes the configured candidate/seed comparisons, records runs, registers successful artifacts, generates model cards, and freezes a selection only after evidence checks pass. The selection uses mean validation Macro F1, applies `effective_tie_delta`, then uses validation p95 latency and deterministic model-ID tie-breaking. A frozen selection is checked against the campaign, tracker, dataset/configuration fingerprints, candidate/seed records, registry checksums, and model cards. The completed Phase 25–26 campaign is documented in `reports/campaigns/phase25-model-training-01.json`; its candidate artifacts remain in the local registry directory used during training and are not committed.

### Card and report recovery

If a trained run and registered artifact are valid but card generation failed, regenerate/recover cards and complete the campaign without retraining:

```bash
python -m agentsfer.train \
  --config configs/base.yaml \
  --campaign-id development-01 \
  --recover-cards
```

If a final evaluation completed and its attempt ledger contains the completed report but updating `reports/final.json` failed, recover the report without loading test data or reevaluating:

```bash
python -m agentsfer.train \
  --config configs/base.yaml \
  --recover-final-report
```

An interrupted validation campaign is not resumable or selectable. Preserve its evidence, then use a new campaign ID; that campaign reruns all configured candidates and seeds. For an interrupted or failed evaluation after possible held-out access, preserve the ledger and lock and request project-lead/instructor review. There is no supported reset or force option.

### Final evaluation and reproducibility

Final evaluation requires an existing completed validation campaign and its verified frozen selection. It reloads train/validation data to confirm the development fingerprint, verifies and loads only the selected artifact, and only then invokes the lazy test loader:

```bash
python -m agentsfer.train \
  --config configs/base.yaml \
  --campaign-id development-01 \
  --final-evaluation
```

The one-command reproducibility workflow is:

```bash
python -m agentsfer.train \
  --config configs/base.yaml \
  --campaign-id feasibility-run-01 \
  --end-to-end
```

Both `--final-evaluation` and `--end-to-end` explicitly authorize access to the held-out subset. **Do not run either during development or CI.** End-to-end first performs validation training and freezes selection, then uses the final-evaluation gate. Replaying only validation experiments does not consume the held-out evaluation allowance. A controlled replay that includes final evaluation is not an additional model-selection experiment and must follow the existing gate and project review controls.

The gate identity is derived before test acquisition from the pinned dataset/revision, official partition, categories, language, sampling seed/policy, issuer-split policy, and quotas. The local ledger records attempt stages and the acquired test-manifest fingerprint. It prevents reuse within that preserved report directory, not across deleted state, separate clones, or machines. Checksums detect changes relative to their recorded manifests; they are not signatures. Never use final metrics to choose or tune a model.

## Registry, cards, and artifact trust

`VersionedModelRegistry` stores immutable versions under `registry/vNNNN`, with metadata and SHA-256 manifests. `load_verified` verifies recorded files before deserialization; external Hugging Face artifacts also require an immutable Hub revision and expected per-file hashes/sizes. Model cards are generated under `registry/model_cards/` from verified registry metadata and successful tracker records. Only the selected registered version is loaded by the predictor.

**Integrity is not authenticity.** SHA-256 confirms that bytes match the manifest in hand; the manifest is not cryptographically signed, so a party able to replace both artifact and manifest can create a matching pair. Classical artifacts use joblib/pickle-based serialization. Loading an untrusted or tampered serialized model can execute code. Load only model bundles produced by trusted, reviewed project workflows with a traceable run, registry version, configuration/dataset fingerprints, and artifact provenance. Do not accept arbitrary uploads or artifacts from unreviewed sources. For external pretrained assets, keep the base checkpoint revision pinned and verify the registered artifact checksums; do not treat a model name alone as provenance.

The registry size limit is 90 MiB per bundle. No production model version is currently committed or registered in the repository. Synthetic test artifacts are temporary test outputs, not deployment models.

The configured `lightweight_huggingface` candidate used `google/bert_uncased_L-2_H-128_A-2` for model and tokenizer at immutable revision `30b0a37ccaaa32f332884b96992754e246e48c5f` in the completed validation campaign. Its trained candidate bundles are preserved locally outside Git; a base checkpoint or development registry version does not constitute a production model.

## Local Gradio application and future Space

The Gradio interface, `app.classify`, and `Predictor` are implemented. The app loads only the explicitly configured registry version and shows a confidentiality warning; application code does not persist or log submitted text. Do not submit confidential or personal business records. This application-level policy does not establish the retention behavior of a future hosting platform.

After a trusted model version is registered, run locally with:

```bash
AGENTSFER_CONFIG=configs/base.yaml \
AGENTSFER_MODEL_VERSION=v0001 \
AGENTSFER_REGISTRY_DIRECTORY=registry \
python app.py
```

No production model is currently registered for the application, no `reports/app_check.txt` local fallback evidence has been produced, and no Hugging Face Space has been created. Deployment therefore remains pending. A future Space requires a reviewed model artifact accessible to the runtime, explicit `AGENTSFER_MODEL_VERSION` and registry configuration, compatible CPU dependencies, and a startup check that confirms the server is reachable and prediction/error cases work. Public-space eligibility, hardware availability, and platform privacy operations have not been verified.

`app.py` reads `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT`; absent those variables it binds to `127.0.0.1:7860`, which is appropriate for local use. For a Space, verify the platform's launch environment binds the app on its externally reachable interface and port; if it does not inject these values, configure `GRADIO_SERVER_NAME=0.0.0.0` and `GRADIO_SERVER_PORT=7860` as Space variables. Do not put credentials in the README or application configuration.

For a future Space repository, Hugging Face documents YAML metadata at the top of its root README. The intended metadata is:

```yaml
---
title: Agentsfer Business Document Classification
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
---
```

This is a deployment template only; this repository is not currently configured as or deployed to a Space. A suggested CPU hardware value does not provision hardware or establish account eligibility. Do not publish a model or create the Space until trusted model availability, privacy restrictions, startup configuration, and local fallback evidence are reviewed.

## Offline quality checks

The automated suite uses synthetic records and injected adapters. CI sets Hugging Face Hub, dataset, and Transformers offline modes for pytest. Dependency installation still uses package indexes; the test process does not need external services, real datasets, model weights, production training, or held-out records.

```bash
conda run -n agentsfer python --version
conda run -n agentsfer python -m pip check
conda run -n agentsfer python -m ruff format --check .
conda run -n agentsfer python -m ruff check .
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  conda run --no-capture-output -n agentsfer python -m pytest -q
git diff --check
```

## Team ownership

- **Muharrem Kaya (`matthewkaya`):** shared contracts, configuration, experiment tracking, registry, model cards, training/evaluation orchestration, integration, and report integration.
- **Ibrahim Gebrel (`igebrel`):** pinned data acquisition and sampling, data-quality/leakage assessments, text features, baseline and classical adapters, and classical development evidence.
- **Stebin George (`stebin-george`):** pretrained adapter, predictor interface, Gradio application, and deployment configuration.

The application and models are feasibility components for the Agentsfer AI Second Brain concept; they are not a complete production document-routing product.
