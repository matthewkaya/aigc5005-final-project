# Data Card: Company Documents v2

> **Status:** Preliminary, partially verified. The 8,000-document subset has not been created. Sections marked **Pending** require dataset-owner validation. The course-specific data-card rubric was not present in this repository; align this scaffold to the handout before submission.

## Dataset identity and source

- **Dataset:** [AyoubChLin/Company-document-dataset-v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2)
- **Pinned revision:** `0e9f5198e7e09f858834e544f96ec12436fdbb5e`
- **License:** Hub card declares Apache-2.0 for generated documents; consult the card for source-database license details.
- **Verified metadata:** dataset-server reports 13 document-type configurations and 32 columns for document-text configurations. The `scans` configuration is a distinct 11-column view. Counts below come from the pinned dataset-server `size` response, not downloaded test records.
- **Count source:** [pinned dataset-server size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).

## Population and instances

One row represents a generated business document with extracted text and structured/source fields. Relevant configured fields include `file_content`, `document_type`, `locale`, `split`, `company`, and `source`. Only `file_content` is permitted as model input; IDs, issuer/source, split/language, structured fields, filenames, and PDF metadata are excluded.

## Raw row counts by selected category

Counts are before English filtering and sampling. The category configurations are views in addition to the combined `all` view; do not add both to estimate unique corpus rows.

| Category | Train | Validation | Test |
|---|---:|---:|---:|
| credit_note | 35,107 | 6,337 | 6,303 |
| invoice | 35,342 | 6,446 | 6,370 |
| packing_slip | 35,040 | 6,456 | 6,244 |
| purchase_order | 36,908 | 6,598 | 6,807 |
| quote | 35,004 | 6,313 | 6,429 |
| receipt | 12,105 | 2,218 | 2,133 |
| shipping_order | 35,182 | 6,274 | 6,291 |
| work_order | 31,152 | 5,782 | 5,691 |
| **Sum of selected category views** | **255,840** | **46,424** | **46,268** |

These are raw counts; the number of English rows per class and split has not yet been measured. Do not infer that the English quotas are met from raw counts.

## Sampling and split policy

- Filter `locale == "en"`; preserve official issuer-held-out train, validation, and test partitions.
- Sampling seed: `42`.
- Targets: 750/category train (6,000), 150/category validation (1,200), 100/category test (800).
- Preserve the test partition for one final evaluation after model selection. No test document contents have been used for development.
- **Pending:** implement bounded download, sampling, split integrity, issuer overlap, duplicate, and template/source leakage reports. The full subset has not been created.

## Observed sample evidence

A previous bounded sample of 800 selected-category rows per train and validation split had non-empty text, no duplicate IDs or exact duplicate texts within the respective sample, and no sampled issuer overlap. Train locale counts were 502 English/298 French; validation locale counts were 771 English/29 French. This sample does not establish corpus-wide cleanliness or English quota sufficiency.

Two English training examples were reviewed only for structural terms. The invoice example included terms such as “bill to,” “qty,” “subtotal,” and “payment terms”; the purchase-order example included “delivery,” “qty,” and “payment terms.” These summaries omit all field values and identifiers; raw text is not reproduced here.

## Collection, preprocessing, and label quality

- **Pending:** pinned selective Parquet acquisition with cache outside the repository, bounded retries/backoff, and column projection.
- **Pending:** null/empty text treatment, label normalization, category counts after English filtering, and class-balanced selection.
- **Pending:** title-masked shortcut analysis, source/template/near-duplicate audit, and reproducible sample fingerprint.
- The documented thirteen type configurations versus an earlier nine-label viewer discrepancy remains unresolved at the viewer level; use actual pinned Parquet labels for validation.

## Privacy, consent, and risks

The dataset is described as synthetic/generated. Synthetic content can still contain realistic personal or business-shaped fields and does not prove privacy safety. The prototype will not copy source rows into reports, logs, cards, or the public demo. No confidential user uploads are permitted. The final data audit and source database license review are **Pending**.

## Bias, representativeness, and intended use

The subset covers eight selected English document types and uses issuer-held-out evaluation. It does not represent all jurisdictions, languages, companies, real operational records, or document quality. Use results only as an academic feasibility assessment and human-review aid.

## Ownership and remaining work

Ibrahim Gebrel owns dataset acquisition, sampling, leakage checks, and the completed data audit. Muharrem Kaya owns this card's integration into the final report. No data module or subset was created in this review phase.
