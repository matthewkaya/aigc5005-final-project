## Team

Muharrem Kaya (`matthewkaya`) owns shared contracts, `configs/`, registry/reports, and orchestration/integration. Ibrahim Gebrel (username pending) owns future `agentsfer/data/`, `features/`, `baselines/`, and `classical/`; Stebin George (username pending) owns future `agentsfer/models/`, inference, `app.py`, and deployment. Each contributes ≥5 meaningful commits; another member reviews each PR.

## Problem and user

Commercial users need to identify mixed business paperwork quickly. This is an academic feasibility prototype.

## Decision it supports

Recommend a business workflow for each document; do not execute it.

## Task and target

Classify extracted English text as credit note, invoice, packing slip, purchase order, quote, receipt, shipping order, or work order. Deploy a public Hugging Face Space. CPU acceptance limit: <5 seconds/document; unmeasured.

## Data

Use [Company Documents v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e), pinned to `0e9f5198e7e09f858834e544f96ec12436fdbb5e` (Hub-declared Apache-2.0 for generated documents). Filter `locale == "en"`, seed 42; target 750/category train, 150 validation, 100 test. Preserve official issuer-held-out splits; test is reserved. **Measured:** Hub exposed 13 type configurations/32 columns. Bounded selected-category samples (800 rows per split) had non-empty text, no duplicate IDs or exact texts within either split, and no sampled issuer overlap. English/French counts: train 502/298, validation 771/29. Sample-only, not corpus-wide. The 8,000-row subset is not created.

## Success

Compare majority class, TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and a lightweight Hugging Face model. Primary metric: Macro F1; proposed validation target ≥0.85, confirm on final test. Keep subset seed 42; pretrained seeds: 17, 42, 73, 101, 2025. Treat differences ≤0.01 as ties; prefer faster/smaller unless classwise errors materially regress. Review confusion/class metrics; analyze ≥10 incorrect validation predictions and report ≥2 evidence-backed findings. Measure CPU batch-one p50/p95 over ≥500 validation texts after warm-up, including tokenization/inference; report load time separately. Metrics/findings/latency are unmeasured.

## Deployment

Public Space, local inference; do not store/log text and warn against confidential uploads.

## Risks

- **429:** fetch pinned Parquet shards/needed columns only; cache by revision; at most five exponential retries honoring `Retry-After`, then resume after cooldown.
- **English quota short:** pre-count by class/split; keep balance and seek approval before changing counts.
- **Leakage:** assert issuer disjointness/unique IDs; hash normalized text; flag 5-gram near duplicates (Jaccard ≥0.90); audit source, variant, business keys, templates. Quarantine duplicates without moving splits; disclose residual overlap (no stable source-row ID).
- **Synthetic/privacy-shaped data:** exclude HR types, avoid real uploads, disclose domain shift; require an approved de-identified pilot.
- **Quality/latency miss:** profile CPU; try smaller local or classical model; report shortfall without test tuning.
- **Nine-label viewer:** pinned revision has 13 configurations; verify Parquet labels and document the unresolved viewer discrepancy.

## Out of scope

OCR, inference-time PDF parsing, information extraction, paid APIs, legal advice, automatic actions. Only `file_content` is model input; exclude IDs, filenames, issuer/source, split/language, structured fields, and PDF metadata. Keep visible titles in primary text and compare a title-masked ablation.

## Capstone link

[Repository](https://github.com/matthewkaya/aigc5005-final-project) implements a proposed Agentsfer ingestion component: text in, document-type scores out for downstream routing, indexing, and organization. It is not the full Second Brain. Add the public Space URL after deployment.
