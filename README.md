# Agentsfer Business Document Classification

**AIGC5005 Capstone Feasibility Prototype**

Agentsfer classifies extracted English text into one of eight business-document categories and returns a suggestion for human review. It does not perform OCR, parse PDFs, or automatically route or act on documents. The prototype uses a public synthetic dataset; its reported validation results are not evidence of performance on real business documents.

Open [Agentsfer on Hugging Face Spaces](https://huggingface.co/spaces/mmatthewkaya/agentsfer-document-classification) to try the classifier. Paste synthetic English text and select **Suggest a label**. Do not submit personal or confidential information. The Space runs on CPU Basic (`cpu-basic`).

**Demonstration video** — [Recorded team presentation and live demonstration](https://drive.google.com/file/d/1tR_Bo4ThzS71pmynif6q35MfQye6-Qqd/view?usp=sharing)

## Final results

The frozen TF-IDF Linear SVM (`v0015`) classified all 700 held-out English documents correctly across seven of eight categories. Accuracy, Macro F1, macro precision and macro recall were each **1.0**, with zero incorrect predictions and CPU batch-one p95 latency of **3.46795535 ms**. The official test split contained no English `work_order` documents. The classifier retained all eight outputs, but the result cannot establish performance on work orders or real business documents.

The [20-run validation campaign](reports/model_comparison.json) selected the model before test scoring. The [revised protocol](reports/revised-seven-category-evaluation.md) and [final report](reports/final.json) document the test sample and results. The results support feasibility for human-reviewed classification on the seven covered synthetic categories. The model met the 0.85 Macro F1 and five-second latency thresholds. The original eight-category coverage and review of ten incorrect validation predictions remain unmet.

See [SCOPE.md](SCOPE.md) for the criteria, [DATA.md](DATA.md) for sampling and leakage checks, and [REPORT.md](REPORT.md) for model comparisons and limitations.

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
registry/                       Selected v0015 bundle and model_cards/
reports/                        Runtime experiments/, campaigns/, final_evaluations/,
                                results.csv, final.json and app_check.txt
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

This executes the configured candidate/seed comparisons, records runs, registers successful artifacts, generates model cards, and freezes a selection only after evidence checks pass. The selection uses mean validation Macro F1, applies `effective_tie_delta`, then uses validation p95 latency and deterministic model-ID tie-breaking. A frozen selection is checked against the campaign, tracker, dataset/configuration fingerprints, candidate/seed records, registry checksums, and model cards. The [unified model validation campaign](reports/campaigns/phase25-model-training-01.json) records all 20 runs. Only the selected bundle is included here.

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

### Final held-out evaluation and reproducibility

The original eight-category attempt stopped before scoring when the English work-order quota failed. The separate `--revised-seven-category-evaluation` protocol completed on 100 documents per covered category. Both [attempt ledgers](reports/final_evaluations/) are preserved. Use the saved results for submission review. Do not rerun either evaluation or the end-to-end workflow.

The gate identity is derived before test acquisition from the pinned dataset/revision, official partition, categories, language, sampling seed/policy, issuer-split policy, and quotas. The local ledger records attempt stages and the acquired test-manifest fingerprint. It prevents reuse within that preserved report directory, not across deleted state, separate clones, or machines. Checksums detect changes relative to their recorded manifests; they are not signatures. Never use final metrics to choose or tune a model.

## Registry, cards, and artifact trust

`VersionedModelRegistry` stores immutable versions under `registry/vNNNN`, with metadata and SHA-256 manifests. `load_verified` verifies recorded files before deserialization; external Hugging Face artifacts also require an immutable Hub revision and expected per-file hashes/sizes. Model cards are generated under `registry/model_cards/` from verified registry metadata and successful tracker records. Only the selected registered version is loaded by the predictor.

**Integrity is not authenticity.** SHA-256 confirms that bytes match the manifest in hand; the manifest is not cryptographically signed, so a party able to replace both artifact and manifest can create a matching pair. Classical artifacts use joblib/pickle-based serialization. Loading an untrusted or tampered serialized model can execute code. Load only model bundles produced by trusted, reviewed project workflows with a traceable run, registry version, configuration/dataset fingerprints, and artifact provenance. Do not accept arbitrary uploads or artifacts from unreviewed sources. For external pretrained assets, keep the base checkpoint revision pinned and verify the registered artifact checksums; do not treat a model name alone as provenance.

The registry size limit is 90 MiB per bundle. The submission includes [the selected model](registry/v0015/) and [its card](registry/model_cards/v0015.md) for local inference.

The configured `lightweight_huggingface` candidate used `google/bert_uncased_L-2_H-128_A-2` for model and tokenizer at immutable revision `30b0a37ccaaa32f332884b96992754e246e48c5f` in the completed validation campaign. Its trained candidate bundles are preserved locally outside Git; a base checkpoint or development registry version does not constitute a production model.

## Local Gradio deployment

[Local verification](reports/app_check.txt) records startup with `v0015`, HTTP 200, an `invoice` suggestion and distinct messages for empty and non-string input.

After activating the project environment, run from the repository root.

```bash
AGENTSFER_CONFIG=configs/base.yaml \
AGENTSFER_MODEL_VERSION=v0015 \
AGENTSFER_REGISTRY_DIRECTORY=registry \
python app.py
```

Open the URL printed at startup (default `http://127.0.0.1:7860`). Use synthetic text only. Do not enter confidential or personal records. A person must review each suggestion.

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

See [Team and sources](REPORT.md#team-and-sources) for the academic AI-use disclosure and source references.
