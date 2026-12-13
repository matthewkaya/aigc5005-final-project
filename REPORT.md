# Agentsfer Business Document Classification: technical report

## Summary

Verdict: feasible with conditions. The final evaluation covered seven English-language document categories because the official test partition contained no eligible English-language Work Order documents. Real-world validation requires representative, approved, de-identified commercial documents.

## Problem and capstone link

Commercial staff manually open mixed email attachments, read each document, assign a type, and file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute a document, and require rework. This prototype returns a suggested type for human review; it does not automate actions or quantify these costs.

Within the Agentsfer AI Second Brain, the proposed ingestion component would supply document-type scores for routing, indexing and organization. Staff would confirm or correct each suggestion before filing.

## Data availability and quality

See [DATA.md](DATA.md) for the data card, detailed quality assessments, and source citations. The selected dataset is `AyoubChLin/Company-document-dataset-v2`, pinned to revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The Hub declares Apache-2.0 for generated documents; source databases have separate licenses whose redistribution obligations remain under review. Pinned metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across selected category configuration views before English filtering. These are configuration-view counts, not unique corpus counts to add to `all`.

Dataset reproducibility verification confirmed the development sample at the pinned revision with 6,000 training and 1,200 validation records, 750 and 150 per category, sampling seed 42. Two loads selected identical records and returned fingerprint `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`, matching the prior report. The sampled partitions had no missing/empty text, duplicate IDs, within-split normalized exact-text duplicates, cross-partition exact-text or ID overlap, or shared issuers. The aggregate verification is in [reports/dataset_reproducibility.json](reports/dataset_reproducibility.json). This check used only development records. It did not reproduce earlier classical experiments. The pinned card lists 13 document-type configurations, of which we selected eight. An earlier viewer displayed nine. The original response is unavailable, so the discrepancy remains unresolved.

## Approach and why

We used only English `file_content` to predict `document_type`, excluding labels and issuer metadata from features. The majority baseline measures performance without text. TF-IDF with Logistic Regression and Linear SVM tests whether word patterns suffice for classification. A two-layer BERT tests whether contextual representations justify the extra CPU cost.

All candidates used the same eight-category development split. Seeds 17, 42, 73, 101 and 2025 measure variation across repeated fits on fixed data. They cannot measure sensitivity to different document samples. The unified model validation campaign used the pinned dataset and configured hyperparameters without accessing the test partition.

We selected by Macro F1 because it weights each category equally. Differences of at most 0.01 are effective ties, resolved by the lower mean validation CPU batch-one p95 latency and then stable model ID. The campaign verifies all candidate/seed records, data and configuration fingerprints, artifact manifests, and model cards before freezing a selected run. The selection is validation-only; final metrics were not used.

## Baseline and final results

### Unified model validation campaign

Campaign `phase25-model-training-01` completed on source revision `6deea2b8485e3e390dc8c6f6d988ac309f353d2d`. The campaign record is sealed with SHA-256 `ca9f7158c1656d314b4a4ab47228885db1d90d6bf186176d118538b83ffa597c`; it verified 20 successful tracker records, 20 registry artifacts, and 20 complete model cards. Full run IDs, seeds, hyperparameters, metrics, per-file hashes, artifact sizes, error-pair counts, and environment versions are in [reports/model_comparison.json](reports/model_comparison.json), [reports/campaigns/phase25-model-training-01.json](reports/campaigns/phase25-model-training-01.json), [reports/experiments/](reports/experiments/), [reports/results.csv](reports/results.csv), and [registry/model_cards/](registry/model_cards/).

The initial `python -m agentsfer.train` invocation failed before training because duplicate module imports caused a class-identity mismatch. The campaign used the same `main()` through the canonical import. A subsequent loader fix normalizes compatible `TrainingData` objects and has a synthetic regression test. The recorded runs predate that change.

The validation CPU latency is the measured batch-one p95 for each run over the validation examples, including the model prediction path implemented by the evaluator. Training duration is wall-clock fit time. Mean and standard deviation below are across the five seeds (sample standard deviation). Artifact sizes describe the saved local candidate bundles; only the selected bundle is committed.

### Candidate comparison

| Candidate | Accuracy mean ± SD | Macro precision mean ± SD | Macro recall mean ± SD | Macro F1 mean ± SD | CPU p95 ms mean ± SD | Fit seconds mean ± SD | Mean artifact size | Validation errors across runs | Complexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Majority class | 0.1250 ± 0.0000 | 0.0156 ± 0.0000 | 0.1250 ± 0.0000 | 0.0278 ± 0.0000 | 0.0053 ± 0.0016 | 0.002 ± 0.001 | 211 bytes | 5250 | 8 empirical class scores |
| TF-IDF + Logistic Regression | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3.8974 ± 0.7455 | 5.874 ± 0.534 | 3,385,721 bytes | 0 | 50,000 TF-IDF features; 400,008 classifier coefficients/intercepts |
| TF-IDF + Linear SVM | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3.4026 ± 0.2568 | 3.087 ± 0.141 | 2,643,462 bytes | 0 | 50,000 TF-IDF features; 400,008 classifier coefficients/intercepts |
| Lightweight Hugging Face (2-layer BERT) | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 5.8699 ± 0.3215 | 87.385 ± 3.533 | 18,265,577 bytes | 3 | 4,386,952 parameters |

The 0.01 tie band includes the two TF-IDF models and BERT. TF-IDF Linear SVM was selected because its mean Macro F1 ties Logistic Regression at 1.0000 and its mean validation p95 is lower (3.403 ms versus 3.897 ms); BERT is also within the tie band but has a higher mean p95 (5.870 ms). The SVM artifact is smaller on average than Logistic Regression’s (2.64 MB versus 3.39 MB), and much smaller than BERT’s (18.27 MB). The campaign froze `tfidf_linear_svm`, version `v0015`, run `a81ba79d-eaea-4b2a-aac8-c5f837afd048`. The selection was frozen before test acquisition.

### Individual validation runs

Each row is one actual completed run. The machine-readable comparison file contains the exact values and provenance fields; this table rounds metrics to six decimals, durations to milliseconds, and latency to microseconds.

| Candidate | Seed | Accuracy | Macro precision | Macro recall | Macro F1 | Fit seconds | CPU p95 ms/document | Version |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Majority class | 17 | 0.125000 | 0.015625 | 0.125000 | 0.027778 | 0.001 | 0.006 | v0001 |
| Majority class | 42 | 0.125000 | 0.015625 | 0.125000 | 0.027778 | 0.001 | 0.007 | v0002 |
| Majority class | 73 | 0.125000 | 0.015625 | 0.125000 | 0.027778 | 0.004 | 0.007 | v0003 |
| Majority class | 101 | 0.125000 | 0.015625 | 0.125000 | 0.027778 | 0.001 | 0.004 | v0004 |
| Majority class | 2025 | 0.125000 | 0.015625 | 0.125000 | 0.027778 | 0.001 | 0.004 | v0005 |
| TF-IDF + Logistic Regression | 17 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 6.341 | 4.098 | v0006 |
| TF-IDF + Logistic Regression | 42 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 6.536 | 3.044 | v0007 |
| TF-IDF + Logistic Regression | 73 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 5.304 | 4.306 | v0008 |
| TF-IDF + Logistic Regression | 101 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 5.642 | 3.227 | v0009 |
| TF-IDF + Logistic Regression | 2025 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 5.548 | 4.812 | v0010 |
| TF-IDF + Linear SVM | 17 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 3.019 | 3.503 | v0011 |
| TF-IDF + Linear SVM | 42 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 3.035 | 3.729 | v0012 |
| TF-IDF + Linear SVM | 73 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 2.979 | 3.171 | v0013 |
| TF-IDF + Linear SVM | 101 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 3.332 | 3.499 | v0014 |
| TF-IDF + Linear SVM | 2025 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 3.072 | 3.112 | v0015 |
| Lightweight Hugging Face (2-layer BERT) | 17 | 0.999167 | 0.999172 | 0.999167 | 0.999167 | 92.857 | 6.275 | v0016 |
| Lightweight Hugging Face (2-layer BERT) | 42 | 0.999167 | 0.999172 | 0.999167 | 0.999167 | 89.002 | 5.787 | v0017 |
| Lightweight Hugging Face (2-layer BERT) | 73 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 85.408 | 5.422 | v0018 |
| Lightweight Hugging Face (2-layer BERT) | 101 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 85.268 | 6.064 | v0019 |
| Lightweight Hugging Face (2-layer BERT) | 2025 | 0.999167 | 0.999172 | 0.999167 | 0.999167 | 84.391 | 5.802 | v0020 |

### Final held-out evaluation

The frozen TF-IDF Linear SVM (`v0015`) classified all 700 held-out English documents correctly across seven of eight categories. Accuracy, Macro F1, macro precision and macro recall were each **1.0**, with zero incorrect predictions and CPU batch-one p95 latency of **3.46795535 ms**. The official test split contained no English `work_order` documents. The classifier retained all eight outputs, but the result cannot establish performance on work orders or real business documents.

The [revised protocol](reports/revised-seven-category-evaluation.md) used 100 documents per covered category after the original attempt stopped before scoring. The model and selection remained unchanged. The [final confusion matrix](reports/final.json) has seven actual labels and eight prediction columns. Each covered class has 100 correct predictions and no document was predicted as `work_order`. The [attempt ledgers](reports/final_evaluations/) preserve both outcomes.

The original target was 800 documents. All 5,691 official Work Order test rows were French. The revised evaluation scored the same seven sets of 100 documents sampled during the first attempt, with no retraining or reselection. Issuer, document-ID and normalized exact-text separation checks against development passed.

### Error analysis and low-margin correct predictions

- The majority baseline produced 5,250 error run instances: in each seed it predicts `credit_note`, so every one of the 150 examples in each of the seven other categories is incorrect. Repeated examples across seeds are counted again; these are not 5,250 distinct documents.
- Logistic Regression and Linear SVM had zero errors across all five validation runs. The ten smallest-margin correct examples per seed show a recurring invoice/quote boundary: 40 of 50 Logistic Regression run instances and 35 of 50 SVM run instances had those two labels as the true/runner-up pair. These are correctly classified examples, not misclassifications.
- BERT produced three errors across five runs: one `invoice` → `shipping_order`, one `shipping_order` → `packing_slip`, and one `shipping_order` → `work_order`. Its challenging correct examples most often paired `invoice` with `credit_note` as the runner-up (48 of 50 run instances combined in the two directions).

Two patterns warrant further study. The TF-IDF models separated all validation examples correctly, yet often ranked invoices and quotes close together. All three BERT mistakes involved shipping orders. The aggregates retain neither IDs nor text, so we cannot establish the causes from individual documents. With zero SVM errors on validation and the revised test, there were no SVM misclassifications to inspect. Neither low-margin correct predictions nor aggregate error counts satisfy the planned manual review of ten actual validation errors.

### Scores, historical comparison, and limitations

The newly reproduced majority and TF-IDF means match the numbers in the earlier classical documentation (majority accuracy 0.125 and Macro F1 0.0278; both TF-IDF models accuracy and Macro F1 1.0000). The older run-level records, original code revision, and associated title-masking/confidence analysis remain unavailable; numerical agreement does not verify those historical experiments. The current campaign did not repeat the title-masking ablation.

Logistic Regression `predict_proba` values have no additional calibration. Linear SVM scores are softmax-normalized decision scores, not calibrated probabilities. BERT softmax scores have no post-training calibration. None should be presented as reliable real-world confidence probabilities.

The selected model met both Macro F1 thresholds (five-seed validation mean and held-out score ≥0.85) and the CPU batch-one p95 target of under five seconds per document on the covered data. The original eight-category English quota failed and the ten-error review with two evidence-backed findings remains incomplete. These gaps limit the verdict to human-reviewed use on the seven tested synthetic categories.

BERT used `google/bert_uncased_L-2_H-128_A-2` and tokenizer at pinned revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. Software versions and hyperparameters are recorded in the run-level evidence. The submission includes the [selected bundle](registry/v0015/) and [model card](registry/model_cards/v0015.md). The other candidate bundles remain outside Git.

## Deployment

The team uploaded all 22 files to [Agentsfer on Hugging Face Spaces](https://huggingface.co/spaces/mmatthewkaya/agentsfer-document-classification). The Gradio Space reached `RUNNING` on `cpu-basic` after an earlier HTTP 402 response. The public app serves the frozen eight-label model and discloses the lack of held-out English work orders.

[Local deployment verification](reports/app_check.txt) records startup with `v0015`, HTTP 200, an `invoice` suggestion and distinct messages for empty and non-string input. See the [local launch instructions](README.md#local-gradio-deployment). Confidential uploads and paid hosting are outside project scope.

## Technical risks that remain

Likelihood and impact are qualitative assessments based on the evidence below. They do not represent measured probabilities or costs.

| Risk | Evidence | Likelihood and impact | What we would do in the first three weeks of the capstone |
|---|---|---|---|
| Missed work orders | No eligible English Work Order test rows were available. | Unknown likelihood, high impact | In week 1, request labelled English work orders from multiple issuers. Keep them under manual review until separately tested. |
| Errors on unfamiliar templates | Both TF-IDF models scored perfectly on synthetic validation data. [Data checks](DATA.md#quality) found shared source attributes. | High likelihood, high impact | In week 2, group documents by issuer and template, check for duplicates and reserve unseen groups for testing. |
| Reviewers overtrust scores | SVM scores lack calibration. Invoice and quote often had close scores. | Medium likelihood, high impact | In week 3, test a review screen that requires confirmation and records corrections. Check invoice and quote disagreements separately. |
| Disclosure of sensitive text | The public Space accepts pasted text. The study used synthetic documents only. | Medium likelihood, high impact | In week 1, agree on de-identification and access controls. Keep business data off the public Space. |
| Demo unavailable | An HTTP 402 response preceded successful CPU deployment. | Low likelihood, moderate impact | In week 1, verify local startup and sample predictions as a fallback. |

## Plan for the capstone

Build a private review queue around `v0015` that shows the suggested type and records the reviewer’s decision before routing. Request approved, de-identified English documents for all eight categories, including work orders, from several issuers and templates. Ask for independently verified labels and anonymous grouping keys so reviewers can resolve label disagreements before scoring.

Reserve an issuer- and template-separated business test set. Check quotas and leakage before scoring the frozen model once. Report class support, per-class recall, the confusion matrix, Macro F1 and CPU batch-one p95. Review at least ten actual development errors if available and document two findings. Report any shortfall explicitly.

Support an eight-category human-reviewed pilot if all quotas and the error-review criterion are met, separation checks pass, Macro F1 reaches 0.85 and p95 stays below five seconds. Missing coverage or incomplete error review keeps the verdict conditional. Failed separation checks invalidate the evaluation. A missed performance threshold or recurring costly misrouting would halt the pilot pending redesign.

## Team and sources

- **Muharrem Kaya (`matthewkaya`):** contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and report integration.
- **Ibrahim Gebrel (`igebrel`):** data acquisition, sampling, leakage controls, features, baseline, classical models, and classical development evidence.
- **Stebin George (`stebin-george`):** pretrained adapter, prediction interface, Gradio app, and deployment configuration.
- **AI-use disclosure:** AI tools assisted with code, tests, and technical documentation for shared contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, documentation and CI consistency revisions, and final rubric alignment. The separate AI-use statement discussed with the instructor provides the team's full contribution details.
- **Dataset and license:** [Pinned dataset card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e); [pinned size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).
- **Dataset creator:** Cherguelaine Ayoub, “Company Documents v2: Synthetic Business Documents,” 2026. [Dataset repository](https://github.com/AyoubCherguelaine/Company-document-dataset-v2).
- **Software and evaluation configuration:** Python 3.12.15 Conda environment and pinned requirements; see `environment.yml`, `requirements.txt`, and `configs/base.yaml`.
