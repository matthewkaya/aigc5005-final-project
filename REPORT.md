# Agentsfer Business Document Classification: technical report

> **Status:** The foundation, data pipeline, classical and pretrained adapters, registry/tracking integration, predictor, and Gradio application are implemented. Earlier project documentation reports development acquisition and quality assessment, fifteen classical validation runs, a title-masked ablation, and confidence/challenging-correct-case analysis. The original run records, sampled-data manifest, and analysis outputs are unavailable in this checkout, so these historical results have not been independently verified or integrated into the unified campaign tracker. Pretrained project experiments, a unified validation campaign and frozen selection, production model registration, CPU benchmarking, final held-out evaluation, and deployment remain pending. See the [Phase 23 evidence inventory](reports/classical-evidence/README.md).

## Summary

This capstone feasibility prototype classifies extracted English business-document text into eight categories and suggests a label for human review. It is one proposed component of Agentsfer's AI Second Brain, not a complete routing product. The dataset is synthetic. Reported classical validation results are unusually high and remain subject to source/template similarity and synthetic-generation limitations. There is not yet a unified project selection, a final held-out result, or a measured CPU latency result, so no feasibility verdict is assigned.

## Problem and capstone link

Commercial staff manually open mixed email attachments, read each document, assign a type, and file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute a document, and require rework. This prototype returns a suggested type for human review; it does not automate actions or quantify these costs.

The repository implements a proposed Agentsfer ingestion capability: extracted text enters, document-type scores leave for downstream routing, indexing, and organization. It demonstrates one component of the AI Second Brain, not the complete commercial product.

## Data availability and quality

See [DATA.md](DATA.md) for the data card, detailed quality assessments, and source citations. The selected dataset is `AyoubChLin/Company-document-dataset-v2`, pinned to revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The Hub declares Apache-2.0 for generated documents; source databases have separate licenses whose redistribution obligations remain under review. Pinned metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across selected category configuration views before English filtering. These are configuration-view counts, not unique corpus counts to add to `all`.

Phase 24 reproduced the configured development data from the pinned revision using the existing pipeline: 6,000 training and 1,200 validation records, 750 and 150 per category, sampling seed 42. Two loads selected identical records and returned fingerprint `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`, matching the prior report. The sampled partitions had no missing/empty text, duplicate IDs, within-split normalized exact-text duplicates, cross-partition exact-text or ID overlap, or shared issuers. The aggregate verification is in [reports/dataset_reproducibility.json](reports/dataset_reproducibility.json). No held-out records were accessed. This verifies the development sampling result; it does not reproduce the historical classical training runs or their analysis outputs.

The pinned dataset card lists 13 document-type configurations, of which the project selects eight. An earlier viewer count of nine could not be reproduced from the pinned card, and the original viewer response is unavailable, so the reason for that display difference is undetermined. The card declares Apache-2.0 for code/generated documents and lists distinct upstream licenses for source databases; source-specific redistribution obligations remain under review. See [DATA.md](DATA.md) for the metadata and limitations.

## Approach and evaluation methodology

The permitted model input is English `file_content` only. The pipeline preserves official issuer-held-out partitions and uses sampling seed 42 with quotas of 750 training, 150 validation, and 100 planned test documents per category. The compared candidates are majority class, TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and a lightweight Hugging Face model. Macro F1 is the primary selection metric. Repeated training seeds are 17, 42, 73, 101, and 2025; they are repeated fits on one fixed development split, not independent data resampling. Differences of at most 0.01 are effective ties, followed by lower validation p95 latency and stable model-ID tie-breaking.

The implemented campaign checks candidate/seed run evidence, data and configuration fingerprints, registry integrity, and model cards before freezing a selected model version and run ID. The final evaluator verifies that selection and the registered artifact before lazy held-out acquisition. Final metrics are not used for model selection. The full project campaign has not yet generated an integrated frozen selection.

The proposed pass criteria remain mean validation Macro F1 ≥0.85 across five seeds, final held-out Macro F1 ≥0.85, CPU batch-one p95 below 5 seconds per document, passing split/leakage controls, and review of at least ten actual validation errors with at least two evidence-backed findings. These criteria are not revised to match observed scores. The validation criterion has partial reported evidence; the final-test and latency criteria are unmeasured. The error-count criterion is unmet for the two TF-IDF models because their reported validation predictions contain no errors.

The planned final report includes accuracy, macro precision/recall/F1, per-class metrics, confusion matrices, seed means and standard deviations, CPU batch-one p50/p95 latency including tokenization/inference, and model load time separately. The existing classical validation summaries are reported below; supporting run-level evidence is outside Git and has not been reconciled with unified tracker/campaign records. Therefore, the summaries are not independently reproduced by the current repository's project campaign.

The TF-IDF models had zero observed validation errors. Accordingly, no incorrect examples are relabeled as errors for analysis: DATA.md records ten challenging correct cases per model and masking-related score changes. The original scope target of reviewing ten actual validation errors is not met for those models. Two evidence-backed observations are reported in DATA.md, and the team's review of the analysis remains pending.

## Classical development results

The baseline is majority-class prediction. The table reports the existing five-seed summaries on the same fixed development split. It is not the result of a unified candidate campaign. Precision/recall details and CPU latency were not supplied in the reported summaries and are left pending.

| Model | Training seeds | Validation accuracy mean ± SD | Validation Macro F1 mean ± SD | Macro precision | Macro recall | CPU p50/p95 (ms/document) | Load time (s) | Final test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 5 | 0.1250 ± 0.0000 | 0.0278 ± 0.0000 | Pending | Pending | Pending | Pending | Not measured |
| TF-IDF + Logistic Regression | 5 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | Pending | Pending | Pending | Pending | Not measured |
| TF-IDF + Linear SVM | 5 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | Pending | Pending | Pending | Pending | Not measured |
| Lightweight Hugging Face | Not trained | Not measured | Not measured | Not measured | Not measured | Pending | Pending | Not measured |

The classical model results used training seeds 17, 42, 73, 101, and 2025. The title-masked ablation used the frozen seed-42 classifiers and reported 100% validation accuracy and Macro F1 for both TF-IDF models under header and full-text category phrase masking. DATA.md contains the conditions, masking statistics, confidence summaries, challenging-correct-case findings, and limitations. The Linear SVM's softmax-transformed decision scores are **uncalibrated scores, not probabilities**. Logistic regression outputs are model probabilities without additional calibration.

Perfect validation results on this synthetic subset do not demonstrate real-world generalization. Repeated synthetic patterns, nearest-neighbor similarity, shared source attributes, and other lexical shortcuts remain plausible. Final feasibility status is **pending** measured unified validation, CPU latency, and final held-out evidence.

## Implementation and experiment status

- **Completed:** typed interfaces/configuration; pinned dataset loading and deterministic development sampling; text-only feature preparation; three classical adapters and a lightweight pretrained adapter implementation; experiment tracking; immutable versioned registry; model cards; campaign/frozen-selection verification; held-out test gate; integrity-verified predictor; Gradio app; and offline synthetic integration tests.
- **Classical evidence:** 15 validation run summaries, title-masked ablation, and confidence/challenging-case analysis are documented. The run-level files remain outside the repository and have not been imported into `reports/experiments/`, `reports/results.csv`, or `reports/campaigns/` as a complete unified campaign. This phase did not rerun or alter those experiment records.
- **Pending experiments and evidence:** run the configured candidates and seeds through the unified validation workflow; train and evaluate the pretrained adapter; integrate verified actual run evidence without duplicate or overwrite; freeze the validation-based project selection; register the selected production model and card; measure CPU inference; acquire and evaluate the reserved test set once; and complete the corresponding final report.
- **Pending deployment:** the Gradio application is implemented, but no trusted production model version is available in the repository, no local live-startup evidence has been recorded, and no Hugging Face Space has been created.

## Deployment

**Implemented, not deployed.** The `app.py` Gradio entry point uses the integrity-verified predictor and requires an explicit model version and registry location. The application warns against confidential document uploads and does not persist or log submitted text in application code. Deployment still requires a trusted registered model artifact, explicit runtime configuration, CPU compatibility/startup validation, a privacy review of the hosting platform, and deployment evidence. The planned local fallback is `reports/app_check.txt`, containing the startup line, one successful prediction, and two meaningful error cases; this evidence is pending. Paid hosting and paid inference are prohibited by project scope.

## Risks and limitations

| Risk | Evidence/status | Mitigation or fallback | Owner |
|---|---|---|---|
| English quota shortfall or Hub HTTP 429 | Development quotas passed; held-out test is unacquired. | Use pinned data and bounded retry; report any held-out quota shortfall without changing targets. | Ibrahim |
| Template/source-record similarity | Development checks found no sampled issuer, ID, or exact-text overlap; near-duplicate and source/template assessments show residual similarity and shared attributes. | Keep audit metadata out of features, review challenging examples, and limit claims to the synthetic subset. | Ibrahim |
| Synthetic-data domain gap and privacy-shaped fields | Publisher describes generated data based on sample databases; this does not establish operational validity or privacy safety. | Use only for academic feasibility and human review. Prohibit confidential uploads; real use requires an approved de-identified pilot. | Team |
| Model quality or latency target miss | Majority validation Macro F1 is below target; TF-IDF summaries are perfect on validation; pretrained, unified selection, final test, and latency evidence are pending. | Report results and limitations separately; exclude test results from tuning. | Team |
| Hosting or artifact readiness | App code exists, but no project model is registered or deployed; host eligibility is unverified. | Produce reviewed model evidence and local startup check before deciding on a public Space; retain the documented local fallback. | Stebin |

## Plan for the capstone

1. **Ibrahim's completed contributions:** pinned development acquisition, quota checks, deterministic sampling, leakage assessments, text features, classical models, and DATA.md. Held-out test acquisition remains deferred.
2. **Stebin's implemented contributions:** pretrained adapter, versioned prediction interface, Gradio app, and deployment configuration. Pretrained project experiments and deployment validation remain pending.
3. **Integration and evaluation:** offline tests cover synthetic adapter discovery and a classical model round trip through tracked artifact registration, integrity-verified loading, and the app interface. The project still needs a unified campaign, frozen selection, and the one authorized held-out evaluation.
4. **Team results work:** integrate only verifiable existing run evidence, review the documented title-masked/challenging-correct-case findings, complete pretrained and CPU latency evidence, and determine the feasibility verdict from measured results.

## Team and sources

- **Muharrem Kaya (`matthewkaya`):** contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and report integration.
- **Ibrahim Gebrel (`igebrel`):** data acquisition, sampling, leakage controls, features, baseline, classical models, and classical development evidence.
- **Stebin George (`stebin-george`):** pretrained adapter, prediction interface, Gradio app, and deployment configuration.
- **AI-use disclosure:** AI tools assisted with code, tests, and technical documentation for shared contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and the documentation/CI consistency revisions in this report. The separate AI-use statement discussed with the instructor provides the team's full contribution details.
- **Dataset and license:** [Pinned dataset card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e); [pinned size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).
- **Dataset creator:** Cherguelaine Ayoub, “Company Documents v2: Synthetic Business Documents,” 2026. [Dataset repository](https://github.com/AyoubCherguelaine/Company-document-dataset-v2).
- **Software and evaluation configuration:** Python 3.12.15 Conda environment and pinned requirements; see `environment.yml`, `requirements.txt`, and `configs/base.yaml`.
