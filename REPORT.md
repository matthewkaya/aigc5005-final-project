# Agentsfer Business Document Classification: technical report

> **Status:** The development dataset and classical model implementations are complete. Fifteen validation-only classical runs, a title-masked ablation, and confidence analysis have been recorded. Pretrained model training, final held-out evaluation, team review of error findings, and deployment remain pending.

## Summary

**Pending experimental results.** The completed summary will cover the business problem, pinned data subset, compared models, validation and final test results, CPU latency, and feasibility verdict. The verdict is pending measured results; the allowed outcomes are **feasible**, **feasible with conditions**, and **not feasible as stated**.

## Problem and capstone link

Commercial staff manually open mixed email attachments, read each document, assign a type, and file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute a document, and require rework. This prototype returns a suggested type for human review; it does not automate actions or quantify these costs.

The repository implements a proposed Agentsfer ingestion capability: extracted text enters, document-type scores leave for downstream routing, indexing, and organization. It demonstrates one component of the AI Second Brain, not the complete commercial product.

## Data availability and quality

See [DATA.md](DATA.md) for the data card. The pinned revision is `0e9f5198e7e09f858834e544f96ec12436fdbb5e`; the Hub declares Apache-2.0 for generated documents and lists separate source-database licenses. Pinned metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across the eight chosen category configurations before English filtering. These are configuration-view counts, not unique corpus counts to add to `all`.

The verified development subset contains 6,000 training and 1,200 validation records, with 750 and 150 examples per category respectively. All development quotas and twelve documented data-quality checks passed. The development fingerprint is `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`. Held-out test data remains unacquired and reserved for the single final evaluation after selection. Development overlap and source/template assessments have documented limits; they do not establish independence across the full source corpus. The wider nine-versus-thirteen label-view discrepancy and source-license redistribution obligations remain unresolved.

## Approach and why

The planned input is English `file_content` only, with official issuer-held-out partitions and seed-42 quotas of 750/category train, 150 validation, and 100 test. The model comparison includes majority class, TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and a lightweight Hugging Face model. Macro F1 is primary because it weights the eight categories equally despite class-size imbalance. Repeated seeds are used; differences ≤0.01 are effective ties, resolved by lower validation p95 latency and stable model ID. Selection uses validation results only, freezes a registered model version, and precedes a single test evaluation.

The planned final report includes accuracy, macro precision/recall/F1, per-class metrics, confusion matrices, seed mean and standard deviation, CPU batch-one p50/p95 latency including tokenization/inference, and load time separately. The classical development runs achieved the validation results summarized below. Since the TF-IDF models made no validation errors, the data card documents ten challenging correct cases per model and masking-related score changes; the team review of those findings remains pending. Proposed gates (not results) are mean validation Macro F1 ≥0.85, final test Macro F1 ≥0.85, CPU p95 <5 seconds/document, and passed leakage controls. No held-out test result is available.

## Baseline and final results

The baseline is majority-class prediction. All three classical candidates completed five training seeds on the fixed seed-42 development split. These results are repeated runs on one split, not independent resampling experiments. The lightweight Hugging Face candidate has not been trained in the project experiment campaign. Detailed title-ablation and confidence evidence is summarized in [DATA.md](DATA.md); run-level files are retained outside the repository.

| Model | Seeds | Validation accuracy mean ± SD | Validation Macro F1 mean ± SD | Macro precision | Macro recall | CPU p50/p95 (ms/document) | Load time (s) | Final test Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 5 | 0.1250 ± 0.0000 | 0.0278 ± 0.0000 | Pending | Pending | Pending | Pending | Reserved |
| TF-IDF + Logistic Regression | 5 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | Pending | Pending | Pending | Pending | Reserved |
| TF-IDF + Linear SVM | 5 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | Pending | Pending | Pending | Pending | Reserved |
| Lightweight Hugging Face | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Reserved |

The three classical models ran on the same development split with training seeds 17, 42, 73, 101, and 2025. Their reported validation accuracy and macro F1 standard deviations were zero. The title-masked validation ablation retained 100% accuracy and macro F1 for both TF-IDF models under header and full-text category phrase masking. See [DATA.md](DATA.md) for confidence, limitations, and per-category analysis.

**Final feasibility verdict:** Pending measured validation and held-out test results.

## Deployment

**Not deployed.** The preferred target is a free public Hugging Face Space with local CPU inference; paid hosting is prohibited. The fallback is local validation recorded in `reports/app_check.txt`, containing the startup line, one valid prediction, and two error messages. The Gradio app is Stebin-owned and unfinished; public Space availability and the local check remain unverified.

## Technical risks that remain

| Risk | Evidence/status | Mitigation or fallback | Owner |
|---|---|---|---|
| English quota shortfall or Hub HTTP 429 | Development quotas passed; held-out test data has not been acquired. | Development acquisition used pinned Parquet and selective columns. Test quota verification is deferred until final model selection; shortfalls will be reported without changing targets. | Ibrahim |
| Template/source-record leakage | Development checks found no shared combined signatures or sampled issuer, ID, or exact-text overlap. This does not prove underlying source independence or rule out all shortcuts. | Keep metadata out of model inputs, review high similarity cases, and interpret the title-masked validation results within the documented synthetic-data limits. | Ibrahim |
| Synthetic-data domain gap and privacy-shaped fields | The publisher describes generated data based on sample databases; this does not establish operational validity or privacy safety. | The intended use is academic feasibility and human review. Confidential uploads are prohibited; real use would require an approved de-identified pilot. | Team |
| Quality/latency target miss | Classical development Macro F1 ranges from 0.0278 to 1.0000; pretrained, held-out test, and CPU latency results are pending. | Report model and latency outcomes separately; retain classical and smaller candidates; exclude test results from tuning. | Team |
| Free public hosting unavailable | Team account eligibility and public deployment have not been tested. | Local app validation is the documented fallback; paid hosting is prohibited. | Stebin |

## Plan for the capstone

1. **Completed Ibrahim contributions:** pinned development acquisition, quota checks, deterministic sampling, leakage assessments, features, classical models, validation experiments, and DATA.md. Held-out test acquisition remains deferred.
2. **Completed Stebin contributions:** pretrained adapter, versioned prediction interface, Gradio app, and deployment configuration. Project pretrained training and deployment validation remain pending.
3. **Integration and evaluation:** integration tests now cover adapter discovery and a synthetic classical model round trip through tracked artifact registration, integrity-verified loading, and the app interface. The team still needs to run the selected project campaign, freeze selection, and perform the one final held-out evaluation.
4. **Team results work:** review the documented challenging validation cases, complete pretrained and latency evidence, and assign the feasibility verdict from measured results.

## Team and sources

- **Muharrem Kaya (`matthewkaya`):** contracts, configuration, tracking, registry, cards, training/evaluation orchestration, integration, and this report integration.
- **Ibrahim Gebrel (`igebrel`):** data acquisition, sampling, leakage controls, features, baseline, classical models, and DATA.md.
- **Stebin George (`stebin-george`):** pretrained adapter, prediction interface, Gradio app, and deployment/local fallback.
- **AI-use disclosure:** AI tools contributed code, tests, and technical documentation for shared contracts, configuration, tracking, registry, model-card generation, and training/evaluation orchestration. The team will provide a separate AI-use statement, as discussed with the instructor, with the complete contribution disclosure.
- **Dataset and license:** [Pinned dataset card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e); [pinned size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).
- **Dataset creator:** Cherguelaine Ayoub, “Company Documents v2: Synthetic Business Documents,” 2026. [Dataset repository](https://github.com/AyoubCherguelaine/Company-document-dataset-v2).
- **Software and evaluation configuration:** Python 3.12.15 Conda environment and pinned requirements; see `environment.yml`, `requirements.txt`, `configs/base.yaml`.
