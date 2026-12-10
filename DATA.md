# Data card: Agentsfer Business Document Classification

> **Status:** Preliminary. Dataset metadata and bounded train/validation observations are verified; the planned 8,000-row English subset, corpus-wide leakage audit, and subset fingerprint are pending. Remaining quality checks are pending and are not represented as observed results. Ibrahim owns the data acquisition and validation work.

## Source and licence

- **Source:** [AyoubChLin/Company-document-dataset-v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2), revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`.
- **License:** the pinned Hub card declares Apache-2.0 for the code and generated documents. Four source databases carry separate licenses: Northwind MIT, AdventureWorks MIT, Chinook MIT, and Sakila BSD-2. Redistribution review of the source-license obligations remains pending.
- **Evidence:** [Pinned revision card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e) and [dataset-server size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e). The card describes synthetic, born-digital documents from four open sample databases with issuing companies generated synthetically.

## Kind of data

Each document row contains an embedded PDF, extracted text, generated business fields, and layout/extraction annotations. The project task uses English extracted text to classify eight business document types. The classifier input boundary is only `file_content`; no structured metadata is passed to a model. Dataset records may contain realistic-looking names, addresses, tax identifiers, amounts, and counterparties despite being described as synthetic.

## Size and columns

The source card reports 353,580 document PDFs overall. Pinned dataset-server metadata reports the following counts for the eight selected category configurations; they are before English filtering and are configuration views, not additional rows to add to the combined `all` configuration.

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
| **Selected configuration-view sum** | **255,840** | **46,424** | **46,268** |

Pinned invoice text configuration metadata exposes 32 columns. The following inventory records the project policy. “Known at prediction time” means available to the text-classifier call after extraction, not merely present in the source row. Nullability and exact field consistency across every selected configuration remain pending.

| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|---|---|---|---|---|
| `pdf` | Embedded source PDF | No | No | OCR/PDF handling is outside this classifier boundary. |
| `file_name` | Dataset path-like filename | No | No | Excluded to avoid filename/template shortcuts. |
| `doc_id` | Document identifier | No | No | Audit/leakage guard only; never a feature. |
| `split` | Official train/validation/test assignment | No | No | Split control only; never a feature. |
| `document_type` | Generator's exact gold category label | No | Target only | Label, not model input. |
| `source` | Source database name | No | No | Potential source-record leakage. |
| `variant` | Generated document variant | No | No | Potential template/label leakage. |
| `company` | Synthetic issuer identifier | No | No | Issuer holdout/audit only. |
| `company_name` | Issuer display name | No | No | Metadata excluded; possible shortcut. |
| `company_sector` | Issuer business sector | No | No | Metadata excluded; possible shortcut. |
| `company_country` | Issuer country | No | No | Metadata excluded; possible shortcut. |
| `company_city` | Issuer city | No | No | Metadata excluded; possible shortcut. |
| `company_tax_id` | Issuer tax identifier field | No | No | Privacy-shaped metadata excluded. |
| `company_locale` | Issuer locale | No | No | Language/issuer metadata excluded. |
| `company_currency` | Issuer currency | No | No | Structured metadata excluded. |
| `number` | Document number | No | No | Identifier/structured value excluded. |
| `issue_date` | Document issue date | No | No | Structured value excluded. |
| `currency` | Document currency | No | No | Structured value excluded. |
| `total` | Document total | No | No | Structured value excluded. |
| `items_count` | Item count | No | No | Structured value excluded. |
| `counterparty_role` | Counterparty role | No | No | Structured/source metadata excluded. |
| `counterparty_name` | Counterparty name | No | No | Privacy-shaped metadata excluded. |
| `layout` | Letterhead layout family | No | No | Potential template leakage. |
| `theme` | Document color theme | No | No | Potential template leakage. |
| `locale` | Document language | No | No | Used only to filter English before modeling. |
| `pages` | Page count | No | No | Document metadata excluded. |
| `extracted_data` | Gold fields serialized as JSON | No | No | Direct label/target leakage risk. |
| `file_content` | Extracted text in reading order | Yes | Yes | Sole permitted model input. |
| `options` | Generated content variation data | No | No | Potential generation/template leakage. |
| `rendered` | Gold fields as printed, serialized | No | No | Direct target leakage risk. |
| `boxes` | Gold-field PDF coordinates | No | No | Annotation metadata excluded. |
| `words` | Words and page bounding boxes | No | No | Extraction/layout annotations excluded. |

The separate `scans` configuration is a page-image view and has a different 11-column schema; it is out of scope. The project has not yet independently verified the entire field inventory across all selected document-type configs.

## Label

`document_type` is the target. The dataset card describes the labels as exact gold labels produced by the document generator and reports self-checks that generated gold values occur in PDF text. The category configuration and row-level `document_type` are both provenance evidence; their agreement in the selected rows remains pending validation. The project selects credit note, invoice, packing slip, purchase order, quote, receipt, shipping order, and work order. The earlier nine-label viewer discrepancy versus thirteen documented type configurations remains unresolved pending selected Parquet label checks.

## Quality

**Verified sample observations:** an earlier bounded sample of 800 selected-category rows each from train and validation had non-empty text, no duplicate IDs or exact duplicate text within each sample, and no sampled issuer overlap. It contained 502 English/298 French train rows and 771 English/29 French validation rows. Two English training examples were summarized without field values: invoice text included “bill to,” “qty,” “subtotal,” “payment terms”; purchase-order text included “delivery,” “qty,” and “payment terms.” These samples do not establish corpus-wide quality or English quota sufficiency.

**Pending checks:** per-class English availability; missing/empty values; category/config-label agreement; cross-split IDs; exact and near duplicates; issuer separation; source-record and template overlap; title shortcut ablation; reproducible subset fingerprint. The intended seed-42 quotas are 750/category train (6,000), 150/category validation (1,200), and 100/category test (800). No subset has been created.

## Bias and privacy

The data is synthetic and derived from four sample databases. It does not represent operational business data, all jurisdictions, company vocabularies, languages, document layouts, or OCR quality. Dataset documentation says issuer splits are grouped, while sources, products, counterparties, layouts, and themes can recur across splits. Synthetic fields can still resemble personal or confidential information. Employment and payslip categories are excluded. Project reports contain no source-row values, submitted text is not persisted or logged, and confidential uploads are prohibited.

## Fingerprint

**Pending.** No fingerprint exists because the reproducible English subset has not been built. The planned fingerprint is a SHA-256 over a canonical manifest containing the pinned revision, categories, official split, filter, per-class sampled IDs, seed, and preprocessing version. Raw IDs remain private and are excluded from public reports.

## Confidentiality statement

Confidential or personal production documents are not authorized. The publisher describes the training corpus as synthetic, which does not establish that every generated value is privacy-safe. Reports and model cards are limited to aggregates and redacted error analysis. The application policy excludes persistence or logging of input text.
