# Scope: Agentsfer Business Document Classification

## Team

- **Muharrem Kaya (`matthewkaya`):** shared contracts, configuration, tracking, registry, model cards, training/evaluation orchestration, integration, and report integration.
- **Ibrahim Gebrel (`igebrel`):** data acquisition, sampling, quality/leakage assessment, text features, baseline and classical models, and classical development evidence.
- **Stebin George (`stebin-george`):** pretrained model adapter, prediction interface, Gradio application, and deployment configuration.

## Problem and user

Commercial staff manually open mixed email attachments, read each file, choose a document type, then file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute work to the wrong queue, and create review and correction costs. The prototype measures classification feasibility; it does not quantify these business costs.

## Decision it supports

Suggest a document type for human review and downstream organization or routing. A wrong suggestion can cause the payment, purchasing, or shipping delays and rework described above; a person remains responsible for routing. The model does not execute business actions.

## Task and target

Classify extracted English text as credit note, invoice, packing slip, purchase order, quote, receipt, shipping order, or work order. The target is dataset `document_type`, a generator-provided exact gold category label associated with each synthetic document; the selected category-specific configurations and row label are retained as provenance. Only `file_content` is model input. OCR, PDF parsing, and automatic routing are out of scope.

## Data and scope

The selected source is [Company Documents v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e), pinned to `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The Hub declares Apache-2.0 for the generated documents; source databases have separate licenses whose redistribution obligations remain under review. Development sampling produced 6,000 training and 1,200 validation records, 750 and 150 per category, with English quotas met. The documented development fingerprint is `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`. The official test split contained no English `work_order` documents. The classifier retained all eight outputs, but the result cannot establish performance on work orders or real business documents. The development subset passed the documented checks, but those results do not establish corpus-wide or real-world independence. See [DATA.md](DATA.md) for detailed methods, evidence, and limitations, including the unresolved dataset label-view discrepancy.

## Success criteria and current evidence

The original proposed feasibility criteria are:

- Mean validation Macro F1 of at least **0.85** over five training seeds.
- Final held-out Macro F1 of at least **0.85**, evaluated once after selection.
- CPU batch-one p95 inference latency below **5 seconds per document**.
- Required split and leakage safeguards pass.
- Review at least **10 actual incorrect validation predictions** and report at least **two evidence-backed findings**.

Differences of at most **0.01** in validation Macro F1 are effective ties, resolved by lower validation p95 latency and then deterministic model ID. These thresholds and criteria are retained; they have not been adjusted to match observed results.

The Phase 25–26 campaign completed all 20 configured runs: four candidates across seeds 17, 42, 73, 101, and 2025. Mean Macro F1 was 0.0278 for the majority baseline, 1.0000 for TF-IDF Logistic Regression and Linear SVM, and 0.9995 for the lightweight Hugging Face candidate. The selected development model is TF-IDF Linear SVM, frozen as registry version `v0015` under campaign `phase25-model-training-01`. Its mean validation CPU batch-one p95 was 3.403 ms. The original 15 classical experiment records remain unavailable; these are new reproduced runs, not historical verification.

The frozen TF-IDF Linear SVM (`v0015`) classified all 700 held-out English documents correctly across seven of eight categories. Accuracy, Macro F1, macro precision and macro recall were each **1.0**, with zero incorrect predictions and CPU batch-one p95 latency of **3.46795535 ms**. See [final results](reports/final.json). The results support feasibility for human-reviewed classification on the seven covered synthetic categories. The model met the 0.85 Macro F1 and five-second latency thresholds. The original eight-category coverage and review of ten incorrect validation predictions remain unmet.

The reproduced TF-IDF models had zero validation errors; BERT had three total error run instances. The baseline errors and model error-pair counts are recorded in [reports/model_comparison.json](reports/model_comparison.json). Ten lowest-margin correct examples per seed were analyzed for each trained model; these are not misclassifications. The campaign identifies recurring invoice/quote low-margin pairs for the TF-IDF models and three BERT error pairs. Since raw examples were not retained and representative manual error review is incomplete, the ten-error review criterion was not met. Earlier title-masking evidence in DATA.md remains historical and unverified.

## Deployment

The team deployed [Agentsfer on Hugging Face Spaces](https://huggingface.co/spaces/mmatthewkaya/agentsfer-document-classification) using CPU Basic (`cpu-basic`). The app suggests one of eight labels for human review. Only seven categories have held-out English results.

[Local verification](reports/app_check.txt) records startup with `v0015`, HTTP 200, an `invoice` suggestion and distinct messages for empty and non-string input. Paid hosting and paid inference APIs are out of scope.

## Risks

- **English quota shortfall** — The [revised protocol](reports/revised-seven-category-evaluation.md) retained 100 documents per covered category and excluded work orders.
- **Leakage and source similarity:** development checks cover issuer separation, IDs, normalized exact-text overlap, near-duplicate similarity, source/template attributes, and label-bearing metadata. The title-masked ablation retained perfect TF-IDF validation classification, but recurring synthetic patterns, shared source attributes, and other lexical shortcuts remain possible.
- **Synthetic-data and privacy-shaped values:** reports exclude raw source rows, confidential uploads are prohibited, and synthetic performance is feasibility evidence only, not real-business generalization.
- **Synthetic-domain generalization:** the reproduced TF-IDF results are perfect and BERT is near-perfect on this fixed synthetic validation subset. CPU batch-one latency is measured, and a development selection is frozen; neither result establishes performance on real commercial documents or unseen issuers/templates. Report limitations and do not tune against the test set.
- **Label-view discrepancy:** the pinned dataset card lists thirteen document-type configurations, and the project selects eight. An earlier viewer displayed nine; its historical response is unavailable, so the cause of that difference remains undetermined.

## Out of scope

OCR, PDF parsing, information extraction, confidential production data, paid hosting, paid inference, legal advice, and automated business actions.

## Capstone link

The [repository](https://github.com/matthewkaya/aigc5005-final-project) implements a proposed Agentsfer ingestion component: extracted text enters, document-type scores leave for human-reviewed routing, indexing, and organization. This is one technical component of the Second Brain, not the complete product.
