# Scope: Agentsfer Business Document Classification

## Team

Muharrem Kaya (`matthewkaya`) owns contracts, configuration, tracking, registry, cards, orchestration, and integration. Ibrahim Gebrel — GitHub username: TBD — owns data acquisition, sampling, leakage checks, features, baseline, and classical models. Stebin George — GitHub username: TBD — owns the pretrained adapter, prediction interface, Gradio app, and deployment.

## Problem and user

Commercial staff manually open mixed email attachments, read each file, choose a document type, then file or forward it. Incorrect classification can delay payment, purchase approval, or shipment, misroute work to the wrong queue, and create review and correction costs. The prototype measures classification feasibility; it does not quantify those business costs.

## Decision it supports

Suggest a document type for human review and downstream organization or routing. A wrong suggestion can cause the payment, purchasing, or shipping delays and rework described above; a person remains responsible for routing. The model does not execute business actions.

## Task and target

Classify extracted English text as credit note, invoice, packing slip, purchase order, quote, receipt, shipping order, or work order. The target is dataset `document_type`, a generator-provided exact gold category label associated with each synthetic document; the selected category-specific configurations and row label are retained as provenance. Only `file_content` is model input. OCR, PDF parsing, and automatic routing are out of scope.

## Data

The selected source is [Company Documents v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e), pinned to `0e9f5198e7e09f858834e544f96ec12436fdbb5e` (Hub-declared Apache-2.0 for generated documents). Pinned size metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across the eight selected category views, before English filtering; these category-view counts are not additional to the combined `all` view. The target seed-42 subset is 6,000 train, 1,200 validation, and 800 test rows. Quota sufficiency and its fingerprint are pending. The design preserves official issuer-held-out partitions and reserves test records until final selection. A prior bounded sample of 800 selected-category rows each from train and validation had non-empty text, no within-sample duplicate IDs or exact text, and no sampled issuer overlap; train locale counts were 502 English/298 French and validation 771/29. These are sample-only observations. Privacy-safe summaries of two English training examples: invoice included terms “bill to,” “qty,” “subtotal,” and “payment terms”; purchase order included “delivery,” “qty,” and “payment terms.” No raw values are reproduced.

## Success

Compare majority class, TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and a lightweight Hugging Face model. Macro F1 weights each class equally despite raw-count imbalance. Proposed feasibility pass: mean validation Macro F1 ≥0.85 over five seeds, final held-out Macro F1 ≥0.85, CPU batch-one p95 <5 seconds/document, leakage checks pass, and at least ten validation errors are reviewed with two evidence-backed findings. Differences ≤0.01 are effective ties. Proposed failure: either Macro F1 gate or latency gate is missed, English quotas cannot be met, or split/leakage safeguards fail. All criteria remain unmeasured; final-test use is once after selection.

## Deployment

The preferred deployment is a free public Hugging Face Space with CPU inference; paid hosting and paid inference APIs are prohibited. If a free public Space is unavailable, the local fallback is `reports/app_check.txt` with the app startup line, one valid prediction, and two error messages. Neither Space deployment nor local app validation has been completed.

## Risks

- **HTTP 429 or insufficient English rows:** the acquisition fallback uses pinned Parquet shards and required columns, revision-keyed caching, `Retry-After`, and bounded exponential backoff. Quota shortfalls are reported without changing targets.
- **Leakage:** planned guards cover issuer separation, document IDs, exact/near duplicates, templates/source records, and label-bearing metadata. Explicit titles remain in primary text and are evaluated with a title-masked ablation.
- **Synthetic-data and privacy-shaped values:** reports contain no source rows, confidential uploads are prohibited, and synthetic performance is limited to feasibility evidence rather than real-business generalization.
- **Model quality or latency miss:** a miss is reported, classical/smaller options remain available, and the reserved test set is excluded from tuning.
- **Label-view discrepancy:** pinned dataset metadata exposes thirteen type configurations while an earlier viewer showed nine. Selected Parquet label validation and reconciliation of any remaining difference are pending.

## Out of scope

OCR, PDF parsing, information extraction, confidential production data, paid hosting, paid inference, legal advice, and automated business actions. The full subset, trained project models, and deployment do not yet exist.

## Capstone link

The [repository](https://github.com/matthewkaya/aigc5005-final-project) implements a proposed Agentsfer ingestion component: extracted text enters, document-type scores leave for human-reviewed routing, indexing, and organization. This is one technical component of the Second Brain, not the complete product.
