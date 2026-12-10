# Agentsfer Business Document Classification — Final Report

> **Status:** Skeleton only. No models have been trained, no final results exist, and no Space has been deployed. Replace every **Pending** field with measured evidence. The course-specific report rubric was not present in this repository; reconcile this structure with the assignment handout before submission.

## Abstract

**Pending.** Summarize the business problem, dataset, methods, measured validation/final results, and feasibility conclusion after experiments.

## 1. Introduction and problem context

**Pending.** Describe manual attachment review and filing, intended users, costs of incorrect classification, and the narrow decision this prototype supports.

## 2. Project objectives and research questions

**Pending.** State whether extracted English text can support human-reviewed classification across eight business document categories under the feasibility and CPU latency constraints.

## 3. Related work and capstone relationship

**Pending.** Cite relevant work and explain how document-type scores can connect to Agentsfer ingestion, organization, indexing, and downstream routing. This prototype is not the complete Second Brain.

## 4. Dataset and data preparation

See [DATA.md](DATA.md). **Pending:** report actual downloaded subset fingerprint, per-class English availability, null handling, deduplication/leakage checks, and final split counts. Preserve official issuer-held-out partitions; keep test contents unavailable during development.

## 5. Methodology and system design

**Pending:** describe text-only feature preparation, shared prediction contract, privacy safeguards, experiment tracking, versioned registry, and model-card generation. Do not describe unimplemented teammate modules as complete.

## 6. Experimental design

**Pending:** majority class; TF-IDF + Logistic Regression; TF-IDF + Linear SVM; lightweight Hugging Face model. Record dependency/model revisions, hyperparameters, seed, dataset/config fingerprints, library versions, and training duration. Compare repeated seeds; treat Macro F1 differences ≤0.01 as effective ties.

Primary metric is Macro F1. Proposed feasibility gate: validation mean Macro F1 ≥0.85 across the declared seed runs; confirm once on the reserved test set after selection. Measure CPU batch-one p50/p95 latency over at least 500 validation examples after warm-up, including tokenization/inference; report model load time separately. These are targets, not results.

## 7. Results

**Pending — no experimental results have been measured.** Do not fill this table with proposed targets or illustrative values.

| Model | Seed(s) | Validation Macro F1 | Validation accuracy | CPU p50/p95 (ms/document) | Load time | Final test Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| Majority class | Pending | Pending | Pending | Pending | Pending | Reserved |
| TF-IDF + Logistic Regression | Pending | Pending | Pending | Pending | Pending | Reserved |
| TF-IDF + Linear SVM | Pending | Pending | Pending | Pending | Pending | Reserved |
| Lightweight Hugging Face | Pending | Pending | Pending | Pending | Pending | Reserved |

## 8. Error analysis

**Pending.** Review at least 10 incorrect validation predictions without publishing raw documents. Report at least two evidence-backed patterns, confusion/classwise metrics, and whether title masking changes performance.

## 9. Discussion, limitations, and ethics

**Pending.** Discuss synthetic-data domain gap, label and template leakage, issuer transfer, English coverage, extraction quality, privacy-shaped values, classwise errors, model size, CPU latency, and limits on generalization. Do not claim production readiness.

## 10. Feasibility conclusion and future work

**Pending.** Declare pass/fail against the explicit criteria in [SCOPE.md](SCOPE.md), disclose misses, and identify the required approved de-identified pilot before any real-data use.

## Deployment status

**Not deployed.** Future deployment target is a public Gradio Space on CPU. Confirm account eligibility, pin Python/Gradio/model revision, include app and dependencies, disable persistence/text logging, add a confidentiality warning, and measure cold start and CPU latency before linking the Space.

## Team contributions

- **Muharrem Kaya:** configuration, contracts, experiment tracking, registry, model cards, report integration, orchestration.
- **Ibrahim Gebrel:** dataset acquisition/sampling/leakage checks, data card, features, baseline and classical models.
- **Stebin George:** pretrained model, prediction interface, Gradio app, deployment.
- **Independent review:** Pending; record reviewer, date, and reviewed changes.

## References and appendices

**Pending.** Add dataset/license references, software versions, model references and immutable revisions, experiment tables, classwise metrics, latency methodology, redacted error analysis, and reproducibility instructions.
