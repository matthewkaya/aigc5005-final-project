# Agentsfer Business Document Classification: technical report

> **Status:** The configured validation campaign completed 20 runs across four candidates and five seeds. Its checksummed evidence selected TF-IDF Linear SVM, registry version `v0015`, for the development prototype. The selected and comparison artifacts are preserved locally outside Git; run metadata, checksums, campaign evidence, and cards are included in this repository. The held-out evaluation, production registration, and deployment remain pending. Ibrahim Gebrel’s earlier classical experiment records are still unavailable and unverified; these new runs are independent reproductions, not verification of those historical records. See the [Phase 23 evidence inventory](reports/classical-evidence/README.md) and [campaign comparison evidence](reports/model_comparison.json).

## Summary

This capstone feasibility prototype classifies extracted English business-document text into eight categories and suggests a label for human review. It is one proposed component of Agentsfer's AI Second Brain, not a complete routing product. The dataset is synthetic. Reported classical validation results are unusually high and remain subject to source/template similarity and synthetic-generation limitations. A validation-based project candidate is frozen and CPU batch-one latency was measured by the campaign. There is no final held-out result, so no overall feasibility verdict is assigned.

## Problem and capstone link

Commercial staff manually open mixed email attachments, read each document, assign a type, and file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute a document, and require rework. This prototype returns a suggested type for human review; it does not automate actions or quantify these costs.

The repository implements a proposed Agentsfer ingestion capability: extracted text enters, document-type scores leave for downstream routing, indexing, and organization. It demonstrates one component of the AI Second Brain, not the complete commercial product.

## Data availability and quality

See [DATA.md](DATA.md) for the data card, detailed quality assessments, and source citations. The selected dataset is `AyoubChLin/Company-document-dataset-v2`, pinned to revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The Hub declares Apache-2.0 for generated documents; source databases have separate licenses whose redistribution obligations remain under review. Pinned metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across selected category configuration views before English filtering. These are configuration-view counts, not unique corpus counts to add to `all`.

Phase 24 reproduced the configured development data from the pinned revision using the existing pipeline: 6,000 training and 1,200 validation records, 750 and 150 per category, sampling seed 42. Two loads selected identical records and returned fingerprint `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`, matching the prior report. The sampled partitions had no missing/empty text, duplicate IDs, within-split normalized exact-text duplicates, cross-partition exact-text or ID overlap, or shared issuers. The aggregate verification is in [reports/dataset_reproducibility.json](reports/dataset_reproducibility.json). No held-out records were accessed. This verifies the development sampling result; it does not reproduce the historical classical training runs or their analysis outputs.

The pinned dataset card lists 13 document-type configurations, of which the project selects eight. An earlier viewer count of nine could not be reproduced from the pinned card, and the original viewer response is unavailable, so the reason for that display difference is undetermined. The card declares Apache-2.0 for code/generated documents and lists distinct upstream licenses for source databases; source-specific redistribution obligations remain under review. See [DATA.md](DATA.md) for the metadata and limitations.

## Approach and evaluation methodology

The model input is English `file_content` only. The reproduced development split has 6,000 training and 1,200 validation documents, eight categories, and fingerprint `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`. The five training seeds (17, 42, 73, 101, 2025) are repeated fits on this same fixed split, not independent data resampling. The campaign used the pinned dataset revision and the configured candidate hyperparameters. It invoked only the training and validation loader; the lazy held-out loader was not invoked.

Macro F1 is the selection metric. Differences of at most 0.01 are effective ties, resolved by the lower mean validation CPU batch-one p95 latency and then stable model ID. The campaign verifies all candidate/seed records, data and configuration fingerprints, artifact manifests, and model cards before freezing a selected run. The selection is validation-only; final metrics were not used.

## Phase 25–26 reproduced candidate campaign

Campaign `phase25-model-training-01` completed on source revision `6deea2b8485e3e390dc8c6f6d988ac309f353d2d`. The campaign record is sealed with SHA-256 `ca9f7158c1656d314b4a4ab47228885db1d90d6bf186176d118538b83ffa597c`; it verified 20 successful tracker records, 20 registry artifacts, and 20 complete model cards. Full run IDs, seeds, hyperparameters, metrics, per-file hashes, artifact sizes, error-pair counts, and environment versions are in [reports/model_comparison.json](reports/model_comparison.json), [reports/campaigns/phase25-model-training-01.json](reports/campaigns/phase25-model-training-01.json), [reports/experiments/](reports/experiments/), [reports/results.csv](reports/results.csv), and [registry/model_cards/](registry/model_cards/).

The initial `python -m agentsfer.train` invocation encountered a duplicate-module class-identity error before training started. The same existing `main()` workflow was then run through the canonical imported module. After the campaign, the loader was narrowly updated to normalize an API-compatible `TrainingData` object through its validated contract; a synthetic regression test covers this entry-point case. This post-campaign correction does not change the code revision or behavior used for the recorded experiments.

The validation CPU latency is the measured batch-one p95 for each run over the validation examples, including the model prediction path implemented by the evaluator. Training duration is wall-clock fit time. Mean and standard deviation below are across the five seeds (sample standard deviation). Artifact sizes describe the saved local candidate bundles; no model binaries are committed.

### Candidate comparison

| Candidate | Accuracy mean ± SD | Macro precision mean ± SD | Macro recall mean ± SD | Macro F1 mean ± SD | CPU p95 ms mean ± SD | Fit seconds mean ± SD | Mean artifact size | Validation errors across runs | Complexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Majority class | 0.1250 ± 0.0000 | 0.0156 ± 0.0000 | 0.1250 ± 0.0000 | 0.0278 ± 0.0000 | 0.0053 ± 0.0016 | 0.002 ± 0.001 | 211 bytes | 5250 | 8 empirical class scores |
| TF-IDF + Logistic Regression | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3.8974 ± 0.7455 | 5.874 ± 0.534 | 3,385,721 bytes | 0 | 50,000 TF-IDF features; 400,008 classifier coefficients/intercepts |
| TF-IDF + Linear SVM | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3.4026 ± 0.2568 | 3.087 ± 0.141 | 2,643,462 bytes | 0 | 50,000 TF-IDF features; 400,008 classifier coefficients/intercepts |
| Lightweight Hugging Face (2-layer BERT) | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 0.9995 ± 0.0005 | 5.8699 ± 0.3215 | 87.385 ± 3.533 | 18,265,577 bytes | 3 | 4,386,952 parameters |

The 0.01 tie band includes the two TF-IDF models and BERT. TF-IDF Linear SVM was selected because its mean Macro F1 ties Logistic Regression at 1.0000 and its mean validation p95 is lower (3.403 ms versus 3.897 ms); BERT is also within the tie band but has a higher mean p95 (5.870 ms). The SVM artifact is smaller on average than Logistic Regression’s (2.64 MB versus 3.39 MB), and much smaller than BERT’s (18.27 MB). The campaign froze `tfidf_linear_svm`, version `v0015`, run `a81ba79d-eaea-4b2a-aac8-c5f837afd048`. This is a frozen development selection, not production registration or authorization to inspect the held-out partition.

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

### Error and challenging-correct-case analysis

- The majority baseline produced 5,250 error run instances: in each seed it predicts `credit_note`, so every one of the 150 examples in each of the seven other categories is incorrect. Repeated examples across seeds are counted again; these are not 5,250 distinct documents.
- Logistic Regression and Linear SVM had zero errors across all five validation runs. The ten smallest-margin correct examples per seed show a recurring invoice/quote boundary: 40 of 50 Logistic Regression run instances and 35 of 50 SVM run instances had those two labels as the true/runner-up pair. These are correctly classified examples, not misclassifications.
- BERT produced three errors across five runs: one `invoice` → `shipping_order`, one `shipping_order` → `packing_slip`, and one `shipping_order` → `work_order`. Its challenging correct examples most often paired `invoice` with `credit_note` as the runner-up (48 of 50 run instances combined in the two directions).

These results support two findings: (1) the two TF-IDF models fit this fixed synthetic development split perfectly, while their smallest score margins repeatedly occur between invoice and quote; (2) the pretrained model made few but recurring shipping-order confusions and was slower and larger than the selected SVM. The challenge counts repeat documents across seeds and retain no document IDs or text. The project criterion to review at least ten actual errors as representative examples is not fully satisfied by aggregate pair counts; no text examples are preserved in the evidence. The zero-error models are not assigned fabricated errors.

### Scores, historical comparison, and limitations

The newly reproduced majority and TF-IDF means match the numbers in the earlier classical documentation (majority accuracy 0.125 and Macro F1 0.0278; both TF-IDF models accuracy and Macro F1 1.0000). The older run-level records, original code revision, and associated title-masking/confidence analysis remain unavailable; numerical agreement does not verify those historical experiments. The current campaign did not repeat the title-masking ablation.

Logistic Regression `predict_proba` values have no additional calibration. Linear SVM scores are softmax-normalized decision scores, not calibrated probabilities. BERT softmax scores have no post-training calibration. None should be presented as reliable real-world confidence probabilities.

The original criteria remain unchanged: mean validation Macro F1 ≥0.85, final held-out Macro F1 ≥0.85, CPU batch-one p95 below 5 seconds per document, split/leakage safeguards, and review of at least ten actual incorrect predictions with two evidence-backed findings. The non-baseline candidates pass the validation Macro F1 target, and observed campaign validation latency is far below the latency limit. Development split controls were verified in Phase 24. The actual-error review criterion remains incomplete for representative non-baseline error analysis, and the held-out criterion is unmeasured. Perfect performance on this synthetic subset does not establish generalization to real commercial documents, unseen issuers, or unseen templates; no overall feasibility verdict is assigned.

BERT used `google/bert_uncased_L-2_H-128_A-2` and tokenizer at pinned revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. Software versions and hyperparameters are recorded in the run-level evidence. All 20 verified model bundles remain in the local external registry directory configured for this workspace; registry binaries are intentionally excluded from Git. To access these bundles in the same workspace, retain the configured `AGENTSFER__REGISTRY__DIRECTORY` value. The checked-in cards, run records, and checksums do not substitute for the actual artifact bytes.

## Implementation and experiment status

- **Completed:** data reproducibility; configured 20-run validation campaign; all four candidates across five seeds; checksummed tracker and registry evidence; model cards; validation-based frozen selection; and CPU batch-one validation latency measurement.
- **Historical classical evidence:** Ibrahim’s earlier 15-run summaries and associated masking/confidence analysis remain reported but unverified because original run records are unavailable. The new classical runs are independently reproduced records.
- **Pending:** one separately authorized held-out evaluation, final report and feasibility verdict; production model registration; application startup/deployment validation; and any real-document or issuer/template generalization study.
- **Deployment:** the Gradio application is implemented but not deployed. No production model is registered, no `reports/app_check.txt` startup evidence exists, and no Hugging Face Space has been created.

## Deployment

**Implemented, not deployed.** The `app.py` Gradio entry point uses the integrity-verified predictor and requires an explicit model version and registry location. The application warns against confidential document uploads and does not persist or log submitted text in application code. Deployment still requires a trusted registered model artifact, explicit runtime configuration, CPU compatibility/startup validation, a privacy review of the hosting platform, and deployment evidence. The planned local fallback is `reports/app_check.txt`, containing the startup line, one successful prediction, and two meaningful error cases; this evidence is pending. Paid hosting and paid inference are prohibited by project scope.

## Risks and limitations

| Risk | Evidence/status | Mitigation or fallback | Owner |
|---|---|---|---|
| English quota shortfall or Hub HTTP 429 | Development quotas passed; held-out test is unacquired. | Use pinned data and bounded retry; report any held-out quota shortfall without changing targets. | Ibrahim |
| Template/source-record similarity | Development checks found no sampled issuer, ID, or exact-text overlap; near-duplicate and source/template assessments show residual similarity and shared attributes. | Keep audit metadata out of features, review challenging examples, and limit claims to the synthetic subset. | Ibrahim |
| Synthetic-data domain gap and privacy-shaped fields | Publisher describes generated data based on sample databases; this does not establish operational validity or privacy safety. | Use only for academic feasibility and human review. Prohibit confidential uploads; real use requires an approved de-identified pilot. | Team |
| Synthetic-domain generalization | TF-IDF models are perfect and BERT is near-perfect on the fixed synthetic validation split; these results do not establish real-business performance. | Preserve the held-out gate and report the synthetic-data, issuer, and template limitations. | Team |
| Hosting or artifact readiness | App code exists, but no project model is registered or deployed; host eligibility is unverified. | Produce reviewed model evidence and local startup check before deciding on a public Space; retain the documented local fallback. | Stebin |

## Plan for the capstone

1. **Ibrahim's completed contributions:** pinned development acquisition, quota checks, deterministic sampling, leakage assessments, text features, classical models, and DATA.md. Held-out test acquisition remains deferred.
2. **Stebin's implemented contributions:** pretrained adapter, versioned prediction interface, Gradio app, and deployment configuration. The configured pretrained candidate was trained in the Phase 25–26 validation campaign; deployment validation remains pending.
3. **Integration and evaluation:** the unified campaign, tracker records, registry checks, model cards, and frozen development selection are complete. One separately authorized held-out evaluation and final feasibility report remain pending.
4. **Team results work:** review the reproduced run evidence and documented historical limitations, preserve the held-out gate, and assess real-world domain limitations without tuning on the held-out set.

## Team and sources

- **Muharrem Kaya (`matthewkaya`):** contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and report integration.
- **Ibrahim Gebrel (`igebrel`):** data acquisition, sampling, leakage controls, features, baseline, classical models, and classical development evidence.
- **Stebin George (`stebin-george`):** pretrained adapter, prediction interface, Gradio app, and deployment configuration.
- **AI-use disclosure:** AI tools assisted with code, tests, and technical documentation for shared contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and the documentation/CI consistency revisions in this report. The separate AI-use statement discussed with the instructor provides the team's full contribution details.
- **Dataset and license:** [Pinned dataset card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e); [pinned size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).
- **Dataset creator:** Cherguelaine Ayoub, “Company Documents v2: Synthetic Business Documents,” 2026. [Dataset repository](https://github.com/AyoubCherguelaine/Company-document-dataset-v2).
- **Software and evaluation configuration:** Python 3.12.15 Conda environment and pinned requirements; see `environment.yml`, `requirements.txt`, and `configs/base.yaml`.
