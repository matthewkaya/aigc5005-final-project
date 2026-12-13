# Scope: Agentsfer Business Document Classification

## Team

- **Muharrem Kaya (`matthewkaya`)** leads integration, tracking, registry, evaluation and reporting.
- **Ibrahim Gebrel (`igebrel`)** covers data, leakage checks, features, baseline and classical models.
- **Stebin George (`stebin-george`)** covers the pretrained adapter, predictor, Gradio and deployment configuration.

## Problem and user

Commercial staff sort mixed email attachments manually. Misfiling can delay payments, purchasing or shipping.

## Decision it supports

Suggest a document type. A person confirms or corrects it before filing or forwarding.

## Task and target

Predict the generator’s `document_type` from English `file_content` alone. The eight planned labels are credit note, invoice, packing slip, purchase order, quote, receipt, shipping order and work order.

## Data

Plan for 750 training, 150 validation and 100 test documents per category from the official splits of [Company Documents v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e), a synthetic dataset. The [verified development sample](DATA.md#dataset-reproducibility-verification) met both quotas (6,000 training and 1,200 validation). Its SHA-256 fingerprint is `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`.

## Success

**Original criteria.** Compare majority class, TF-IDF Logistic Regression, TF-IDF Linear SVM and lightweight BERT. Require mean validation Macro F1 ≥0.85 over five seeds and held-out Macro F1 ≥0.85 in one evaluation after selection. Break validation ties within 0.01 by lower p95 latency, then model ID. Require CPU batch-one p95 below five seconds per document, all English quotas and passing split and leakage checks. Review at least ten actual validation errors and report two evidence-backed findings.

**Outcome.** Across [20 runs](reports/model_comparison.json), Linear SVM tied Logistic Regression at mean Macro F1 of 1.0000 and won on latency (3.403 ms mean p95). No eligible English work orders were available for the planned 800-document test. The [revised evaluation](reports/final.json) passed separation checks and scored 700/700 across seven categories (Macro F1 1.0, p95 3.46795535 ms). Eight-category coverage and the ten-error review remain unmet. The SVM made zero validation errors.

## Deployment

The planned free CPU [Gradio Space](https://huggingface.co/spaces/mmatthewkaya/agentsfer-document-classification) launched on CPU Basic with a [verified local fallback](reports/app_check.txt).

## Risks

English quotas may fail, synthetic templates may inflate scores and unfamiliar issuers may reduce accuracy. Use only synthetic text in the public app.

## Out of scope

OCR, PDF parsing, information extraction, confidential production data, paid hosting or inference, legal advice and automated business actions.

## Capstone link

The [prototype](https://github.com/matthewkaya/aigc5005-final-project) supplies document scores for human-reviewed routing and indexing in the Agentsfer AI Second Brain.
