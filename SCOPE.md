# Scope: Agentsfer Business Document Classification

## Team

Muharrem Kaya (`matthewkaya`) owns shared contracts, configuration, tracking, registry, model cards, and integration. Ibrahim Gebrel (GitHub username pending verification) owns data acquisition, sampling, leakage checks, features, and classical models. Stebin George (GitHub username pending verification) owns the pretrained model, prediction interface, Gradio app, and deployment. The repository collaborator and contributor lists currently expose only `matthewkaya`; no teammate handle is inferred.

## Problem and user

Commercial staff currently open mixed email attachments, read each document, choose a type, and file or forward it manually. A wrong label can delay payment, purchasing approval, or shipment, send a document to the wrong queue, or require rework; the prototype does not quantify those costs.

## Decision it supports

Suggest a document type for human review and downstream organization or routing. It does not execute business actions.

## Task and target

Classify extracted English text into credit note, invoice, packing slip, purchase order, quote, receipt, shipping order, or work order. OCR, PDF parsing, and automatic routing are out of scope.

## Data

Use [Company Documents v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e), revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`, Hub-declared Apache-2.0 for generated documents. The pinned dataset-server size metadata reports 255,840 train, 46,424 validation, and 46,268 test rows across the eight selected category configurations, before English filtering; these are category-config totals, not unique counts to add to the combined `all` view. Per-category English quota sufficiency remains unverified. The planned seed-42 subset is 6,000 train, 1,200 validation, and 800 test documents. Preserve official issuer-held-out splits and reserve test data until final evaluation. A bounded earlier sample of 800 selected-category records per train and validation split had non-empty text and no within-sample duplicate IDs or exact texts; sampled English/French counts were train 502/298 and validation 771/29. These are sample observations, not corpus-wide checks. In two English training examples, invoice text included terms such as “bill to,” “qty,” “subtotal,” and “payment terms”; purchase-order text included “delivery,” “qty,” and “payment terms.” These structure-only summaries omit document values and identifiers.

## Success

Compare majority class, TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and a lightweight Hugging Face model. Macro F1 gives each class equal weight despite observed raw-count imbalance (for example, selected receipt config: 16,456 rows; purchase order: 50,313). **Feasibility pass:** mean validation Macro F1 ≥0.85 over five seeded runs, CPU batch-one p95 prediction latency <5 seconds/document after warm-up, leakage guards pass, and at least 10 validation errors receive review with two evidence-backed findings. Differences ≤0.01 are effective ties. **Failure:** the validation mean or final one-time held-out Macro F1 is below 0.85, CPU p95 is ≥5 seconds, English quotas cannot be met, or split/leakage controls cannot be preserved. Test is used once after model selection, never for tuning. All targets are proposed and unmeasured.

## Deployment

Target a public Gradio Space on CPU with no text persistence or logging. `app.py`, model artifact choice, account access, and deployment remain unfinished. Current Hugging Face documentation says CPU Basic has no hourly compute charge, while creating a new Gradio/Docker Space requires an eligible paid plan; verify the team's account before deployment.

## Risks

- **429 or incomplete English quotas:** fetch only pinned Parquet shards/columns, cache by revision, honor `Retry-After`, retry with bounded exponential backoff, and report shortfalls without changing quotas.
- **Leakage:** assert issuer disjointness and unique IDs; audit exact/near duplicates, templates, source records, and label-bearing metadata; only document text is model input. Keep explicit titles in primary text and report a title-masked ablation.
- **Synthetic-data/domain gap or privacy-shaped fields:** exclude HR document types, publish no record values, prohibit confidential uploads, and treat performance as synthetic-data feasibility only.
- **Quality or latency failure:** report the miss, compare classical/smaller models, and do not tune against test data.
- **Hub label-view discrepancy:** the pinned dataset metadata exposes 13 document-type configurations; the earlier viewer displayed nine. Use pinned Parquet labels and document any remaining discrepancy.

## Out of scope

OCR, inference-time PDF parsing, information extraction, paid inference APIs, legal advice, confidential production data, and automated actions. No full 8,000-row subset, trained model, or deployed Space currently exists.

## Capstone link

[Repository](https://github.com/matthewkaya/aigc5005-final-project) implements a proposed Agentsfer ingestion component: extracted text in, document-type scores out for downstream routing, indexing, and organization. It demonstrates one technical component of the Second Brain, not the complete product. Add the public Space link only after deployment.
