# Data card: Agentsfer Business Document Classification

The frozen TF-IDF Linear SVM (`v0015`) classified all 700 held-out English documents correctly across seven of eight categories. Accuracy, Macro F1, macro precision and macro recall were each **1.0**, with zero incorrect predictions and CPU batch-one p95 latency of **3.46795535 ms**. The official test split contained no English `work_order` documents. The classifier retained all eight outputs, but the result cannot establish performance on work orders or real business documents. See [final metrics](reports/final.json).

[Agentsfer on Hugging Face Spaces](https://huggingface.co/spaces/mmatthewkaya/agentsfer-document-classification) runs on CPU Basic. Use synthetic examples only. The app can predict `work_order` even though the English test subset has no examples of that label.

[Local verification](reports/app_check.txt) records startup with `v0015`, HTTP 200, an `invoice` suggestion and distinct messages for empty and non-string input.

## Final holdout limitation and recovery protocol

On 2026-12-12, the authorized final-evaluation attempt failed during test acquisition. Metadata-only counts from the cached projected test shards show that the pinned `work_order` test partition has 5,691 rows and zero `locale=en` rows; all 5,691 are `fr`. Each of the other seven configured categories has at least 1,000 English test rows. This is a source-availability limitation. The investigation read only `document_type`, `split`, and `locale` from held-out shards and did not inspect document text or predictions. The failed attempt is preserved in `reports/final_evaluations/0bd6c9fded7e608ccada0943eb8d2672900c9ec6c76ca81780b2e41d55f2f3eb.json`; its identity is spent under the existing gate and must not be retried or reset.

The public alternatives reviewed so far do not satisfy the frozen eight-class, English-only, 100-per-class requirement:

- [Sinabis 1M synthetic DOCX](https://huggingface.co/datasets/sinabis-group/sinabis-1m-synthetic-docx) is CC BY 4.0 and reports 817,210 English documents overall, but its 55-type taxonomy does not provide the exact eight labels and its published Parquet data is a single training split.
- [Sinabis 10K synthetic PDF](https://huggingface.co/datasets/sinabis-group/sinabis-10k-synthetic-pdf) is CC BY 4.0 and includes some related types, but not all eight exact labels and has a single training split.
- [Hyperbots synthetic document classification](https://huggingface.co/datasets/hyperbots-inc/synthetic-doc-classification) is CC BY 4.0, but contains 248 pages total (eight per class), below the required quota.
- [CompanyDocuments v1](https://huggingface.co/datasets/AyoubChLin/CompanyDocuments) is Apache-2.0 and English, but has only four document categories and a train-only split.

**Revised protocol:** `revised_seven_category_english_test_v1` covers the seven categories with English rows in the pinned official test split: `credit_note`, `invoice`, `packing_slip`, `purchase_order`, `quote`, `receipt`, and `shipping_order`. It samples 100 per category (700 total), with seed 42 and the existing `sha256_seed_doc_id_v1` policy. The classifier and original eight-category validation selection remain unchanged. `work_order` is excluded from this protocol because its English test availability is zero; its generalization is unverified. This is explicitly a seven-of-eight category evaluation, not a full eight-category result. A separate held-out identity (`32b07fb4ef2b55b289ee400876fdf0a525f6b71ac447e9e67190f6dcd5904af5`) preserves the failed original ledger. The protocol checks issuer, document-ID, and normalized exact-text separation from development before scoring, and treats any prediction of the excluded `work_order` label as an incorrect prediction. The pre-registered methodology and results are in [the revised evaluation report](reports/revised-seven-category-evaluation.md).

## Dataset reproducibility verification

The existing `agentsfer.data.load_training_data` pipeline loaded only the configured training and validation partitions from `AyoubChLin/Company-document-dataset-v2` at revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`. The configured seed was 42. Two independent loads from the pinned source and local projected-shard cache selected identical document IDs and labels and produced the same fingerprint. The lazy held-out loader was not invoked.

| Check | Training | Validation |
|---|---:|---:|
| Documents | 6,000 | 1,200 |
| Documents per selected category | 750 | 150 |
| English documents | 6,000 | 1,200 |
| Missing or empty text in selected sample | 0 | 0 |
| Duplicate document IDs in selected sample | 0 | 0 |
| Duplicate normalized text within split | 0 | 0 |
| Rows with an unexpected official split | 0 | 0 |

There were zero cross-partition duplicate document IDs, normalized exact-text matches, or shared issuers. All eight configured category quotas matched. See the [machine-readable aggregate evidence](reports/dataset_reproducibility.json) for per-category counts, repeat-sampling checks, and the source-card checksum. It contains no record IDs or document text.

| Fingerprint comparison | SHA-256 |
|---|---|
| Reproduced | `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84` |
| Previously reported | `834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84` |
| Result | MATCH |

The current Codespace retains the 73 projected training/validation Parquet shards (80,076,890 bytes) in a revision-keyed cache outside the repository. Set `AGENTSFER_DATA_CACHE` to that same external cache root when running the existing pipeline again. The absolute machine path is intentionally not stored in this repository. This verification used no test files and involved no model training.

### Label-count and licensing metadata review

The pinned dataset card's configuration metadata lists 13 document-type configurations. The project intentionally selects eight of them: `credit_note`, `invoice`, `packing_slip`, `purchase_order`, `quote`, `receipt`, `shipping_order`, and `work_order`. The card checksum and complete type list are recorded in the verification JSON. The earlier nine-label viewer observation is not reproduced by the pinned card; the historical viewer response is unavailable, so its cause remains undetermined. This does not change the configured eight-category experiment.

The pinned card declares Apache-2.0 for the dataset code and generated documents, and lists Northwind, AdventureWorks, and Chinook source data as MIT and Sakila source data as BSD-2. Those declarations do not replace review of the included source-license terms or establish that every source-derived field can be redistributed. Source-license obligations remain a separate review item; no records or license files were added to Git. [Pinned dataset card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/blob/0e9f5198e7e09f858834e544f96ec12436fdbb5e/README.md).

## Source and licence

- **Source:** [AyoubChLin/Company-document-dataset-v2](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2), revision `0e9f5198e7e09f858834e544f96ec12436fdbb5e`.
- **License:** The pinned Hub card declares Apache-2.0 for the code and generated documents. Four source databases carry separate licenses: Northwind MIT, AdventureWorks MIT, Chinook MIT, and Sakila BSD-2. Redistribution review of the source-license obligations remains pending.
- **Evidence:** [Pinned revision card](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2/tree/0e9f5198e7e09f858834e544f96ec12436fdbb5e) and [dataset-server size metadata](https://datasets-server.huggingface.co/size?dataset=AyoubChLin%2FCompany-document-dataset-v2&revision=0e9f5198e7e09f858834e544f96ec12436fdbb5e).
- **Dataset provenance:** The dataset contains synthetic, born-digital business documents derived from four open sample databases, with synthetically generated issuing companies.
- **Reproducibility:** Dataset acquisition uses the pinned repository revision rather than an unversioned or continuously changing dataset reference.

### Previously reported acquisition telemetry

The table records the original acquisition measurements. The later reproducibility check verified 73 training and validation shards in a separate external cache without repeating these measurements.

The development dataset was acquired using revision-specific Parquet shards and column projection. Only the fields required for document classification, deterministic sampling, and data quality assessment were retained in the local cache.

The embedded PDF files, image data, and unnecessary structured annotations were excluded from the projected cache.

| Acquisition measurement | Observed result |
|---|---:|
| Required development shards | 73 |
| Completed development shards | 73 |
| Previously cached shards | 1 |
| Newly acquired shards | 72 |
| Remaining development shards | 0 |
| Total cached Parquet files | 73 |
| Total projected cache size | 76.37 MiB |
| System network data received | 9,942.39 MiB |
| System network data sent | 403.82 MiB |
| Acquisition elapsed time | 120.26 minutes |
| Held-out test acquisition | Deferred |
| Development acquisition status | Completed |

Network measurements were collected at the system level during acquisition. They represent observed network activity rather than an exact measurement of Hugging Face dataset-specific transfer volume. The difference between network transfer and retained cache size demonstrates that column projection substantially reduces retained storage but does not necessarily prevent additional remote data transfer.

The revision-specific cache is maintained outside the Git repository. Raw dataset records and cached Parquet files are not intended for inclusion in version control.

## Kind of data

Each document row contains an embedded PDF, extracted text, generated business fields, and layout/extraction annotations.

The project uses English extracted text to classify eight business document types. The classifier input boundary is restricted to `file_content`. Structured metadata, document identifiers, issuer identifiers, source database names, and generation attributes are excluded from model inputs.

Dataset records may contain realistic-looking names, addresses, tax identifiers, amounts, and counterparties despite being described as synthetic.

The project uses supervised multiclass document classification, with `document_type` representing the target label.

## Size and columns

The source card reports 353,580 document PDFs overall. Pinned dataset-server metadata reports the following counts for the eight selected category configurations. These counts are before English filtering and represent configuration views, not additional rows to add to the combined `all` configuration.

### Original selected configuration sizes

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

The original test counts are publisher metadata and do not represent independently acquired or inspected held-out test records.

### Verified English document availability

All 73 required development Parquet shards were acquired and examined for English-language document availability.

| Category | English train | English validation | Quota verification |
|---|---:|---:|---|
| credit_note | 22,348 | 4,169 | PASS |
| invoice | 22,279 | 4,233 | PASS |
| packing_slip | 22,354 | 4,257 | PASS |
| purchase_order | 23,560 | 534 | PASS |
| quote | 22,320 | 4,153 | PASS |
| receipt | 6,533 | 2,189 | PASS |
| shipping_order | 22,501 | 4,178 | PASS |
| work_order | 19,759 | 5,782 | PASS |
| **Total** | **161,654** | **29,495** | **PASS** |

A total of 191,149 English development documents were identified across the selected categories.

Every selected category satisfied the required training and validation sampling quotas. No reduction or modification of the planned development quotas was necessary.

### Balanced dataset construction

The development subset was constructed using deterministic sampling with seed 42 while preserving the official issuer-held-out partition assignments.

| Category | Sampled train | Sampled validation | Scored test |
|---|---:|---:|---:|
| credit_note | 750 | 150 | 100 |
| invoice | 750 | 150 | 100 |
| packing_slip | 750 | 150 | 100 |
| purchase_order | 750 | 150 | 100 |
| quote | 750 | 150 | 100 |
| receipt | 750 | 150 | 100 |
| shipping_order | 750 | 150 | 100 |
| work_order | 750 | 150 | 0 |
| **Total** | **6,000** | **1,200** | **700** |

The verified development subset contains 7,200 documents. Each category represents 12.5% of its respective development partition.

The three partitions contributed 7,900 documents in total.

The test loader was not invoked during development dataset construction or quality assessment.

### Sampling policy

The dataset sampling policy is defined as follows:

- Dataset revision: `0e9f5198e7e09f858834e544f96ec12436fdbb5e`.
- Language filter: English (`locale = en`).
- Number of selected categories: eight.
- Sampling seed: 42.
- Training quota: 750 documents per category.
- Validation quota: 150 documents per category.
- Scored test quota: 100 documents per category.
- Sampling method: deterministic SHA-256 ranking using the sampling seed and document identifier.
- Partition policy: preserve official train, validation, and test assignments.
- Feature policy: use only `file_content` as model input.
- Held-out policy: defer test acquisition and evaluation until final model selection.

Sampling is performed across eligible records rather than selecting only the first available rows.

### Column inventory

The source text configuration exposes 32 columns. Schema inspection of the first train and validation shard for each selected category confirmed the expected 32-column inventory and the required projected string fields. Projected fields were also checked during development shard acquisition.

“Known at prediction time” means available to the text-classifier call after extraction, not merely present in the source row.

| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|---|---|---|---|---|
| `pdf` | Embedded source PDF | No | No | OCR/PDF handling is outside the classifier boundary. |
| `file_name` | Dataset path-like filename | No | No | Excluded to avoid filename/template shortcuts. |
| `doc_id` | Document identifier | No | No | Sampling and leakage audit only; never a feature. |
| `split` | Official train/validation/test assignment | No | No | Partition control only; never a feature. |
| `document_type` | Generator's exact gold category label | No | Target only | Label, not model input. |
| `source` | Source database name | No | No | Potential source-record leakage. |
| `variant` | Generated document variant | No | No | Potential template/label leakage. |
| `company` | Synthetic issuer identifier | No | No | Issuer holdout and audit only. |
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

### Projected acquisition columns

The local projected cache retains the following ten columns:

- `doc_id`
- `split`
- `document_type`
- `locale`
- `company`
- `source`
- `variant`
- `layout`
- `theme`
- `file_content`

These columns support deterministic sampling, language filtering, label verification, issuer separation, source and template assessment, and document classification.

Only `file_content` is permitted as a model feature. The target label and audit metadata are not included in the feature representation.

The separate `scans` configuration is a page-image view with a different 11-column schema and remains outside the project scope.

The full nullability characteristics of excluded columns and the held-out test schema have not been independently audited.

## Label

The supervised classification target is `document_type`.

The dataset card describes the labels as exact gold labels produced by the document generator and reports self-checks that generated gold values occur in PDF text.

The eight selected classification labels are:

1. `credit_note`
2. `invoice`
3. `packing_slip`
4. `purchase_order`
5. `quote`
6. `receipt`
7. `shipping_order`
8. `work_order`

Category configuration and row-level label agreement are enforced during development data loading.

The selected development subset contained zero invalid document labels, and all eight categories satisfied their required sampling quotas.

The earlier nine-label viewer discrepancy versus thirteen documented type configurations does not prevent use of the eight explicitly selected and verified development categories. The broader viewer discrepancy has not been independently resolved.

## Quality

### Earlier bounded observations

An earlier bounded sample of 800 selected-category rows each from train and validation had non-empty text, no duplicate IDs or exact duplicate text within each sample, and no sampled issuer overlap.

It contained 502 English and 298 French training rows, and 771 English and 29 French validation rows.

These preliminary observations have been supplemented by complete development acquisition, balanced subset construction, and the following quantitative assessments.

### Development data quality and leakage verification

The balanced development subset was evaluated for missing required fields, language consistency, label validity, official partition consistency, duplicate identifiers, exact duplicate text, and cross-partition overlap.

| Verification | Observed count | Status |
|---|---:|---|
| Missing required fields | 0 | PASS |
| Non-English documents | 0 | PASS |
| Invalid document labels | 0 | PASS |
| Incorrect training split | 0 | PASS |
| Incorrect validation split | 0 | PASS |
| Duplicate training IDs | 0 | PASS |
| Duplicate validation IDs | 0 | PASS |
| Duplicate training text | 0 | PASS |
| Duplicate validation text | 0 | PASS |
| Cross-partition ID overlap | 0 | PASS |
| Cross-partition issuer overlap | 0 | PASS |
| Cross-partition exact text overlap | 0 | PASS |

All twelve development quality checks passed.

The results apply to the sampled 7,200-document development subset and do not establish the absence of every possible leakage mechanism across the entire source corpus.

The lazy final-evaluation loader also checks the acquired test subset against the development partitions before returning it to evaluation: issuer overlap, document ID overlap, and normalized exact-text overlap are rejected. The text check hashes NFKC-normalized, case-folded text with whitespace collapsed; error messages report overlap counts rather than document text. The revised 700-document subset passed these checks before scoring.

### Issuer and source separation

| Measurement | Observed result |
|---|---:|
| Training documents | 6,000 |
| Validation documents | 1,200 |
| Unique training issuers | 27 |
| Unique validation issuers | 5 |
| Shared issuers | 0 |
| Unique training sources | 4 |
| Unique validation sources | 3 |
| Shared sources | 3 |

The absence of shared issuers confirms that the sampled development partitions preserve issuer separation.

However, three source database categories occur in both partitions. Consequently, issuer separation does not establish source-record independence or eliminate all potential source-related shortcuts.

Source metadata is excluded from model features.

### Near-duplicate assessment

A development-only near-duplicate assessment was conducted to investigate text similarity between training and validation documents.

The assessment used:

- Character-level TF-IDF with 3–5 character n-grams.
- Numeric normalization.
- Cosine similarity.
- TF-IDF fitting on training documents only.
- Validation-to-training nearest-neighbor comparison.

The assessment included all 6,000 sampled training documents and 1,200 sampled validation documents.

| Similarity statistic | Observed value |
|---|---:|
| Mean nearest similarity | 0.7484 |
| Median nearest similarity | 0.7437 |
| 95th percentile | 0.8670 |
| Maximum nearest similarity | 0.9652 |

| Similarity threshold | Validation documents | Percentage |
|---|---:|---:|
| At least 0.80 | 288 | 24.00% |
| At least 0.90 | 29 | 2.42% |
| At least 0.95 | 1 | 0.08% |
| At least 0.99 | 0 | 0.00% |

Additional nearest-neighbor observations:

| Measurement | Observed count |
|---|---:|
| Nearest matches sharing source | 851 |
| Nearest matches sharing label | 1,086 |

Although no cross-partition exact text duplicates were detected, the near-duplicate assessment identified substantial textual similarity for some validation documents.

In particular, 29 validation documents reached a cosine similarity of at least 0.90, and one reached at least 0.95.

These observations indicate potential residual similarity arising from repeated business terminology, synthetic generation patterns, and shared source characteristics. High similarity alone does not prove that two documents represent the same underlying business record.

The assessment is diagnostic and does not establish complete source-record independence. These results must be considered when interpreting validation performance and generalization claims.

No raw document text was displayed, and the held-out test loader was not invoked.

### Source and template assessment

The sampled development metadata was examined for overlap in source, layout, theme, and variant attributes.

| Attribute | Unique train | Unique validation | Shared values | Validation overlap |
|---|---:|---:|---:|---:|
| Source | 4 | 3 | 3 | 100.00% |
| Layout | 4 | 2 | 2 | 100.00% |
| Theme | 5 | 4 | 4 | 100.00% |
| Variant | 16 | 9 | 9 | 100.00% |

Every observed validation attribute value in these individual fields was also represented in training.

A combined template signature assessment produced the following results:

| Measurement | Observed result |
|---|---:|
| Unique training signatures | 108 |
| Unique validation signatures | 17 |
| Shared combined signatures | 0 |
| Validation documents with shared signatures | 0 |
| Validation document overlap | 0.00% |

The absence of shared combined signatures is encouraging under the implemented signature definition. However, individual source and template-related attributes overlap across partitions.

Therefore, the combined signature result should not be interpreted as proof that all template families, rendering patterns, or underlying source records are independent.

All source and template attributes are excluded from model inputs. No raw document text was displayed during the assessment.

### Document title shortcut assessment

A development-only title shortcut assessment was conducted to determine whether document category phrases occur directly within the extracted document text.

The assessment used case-insensitive category phrase matching within the first 300 characters and across the complete document text.

| Measurement | Training | Validation |
|---|---:|---:|
| Total documents | 6,000 | 1,200 |
| Title matches in first 300 characters | 2,426 | 1,050 |
| Header title match percentage | 40.43% | 87.50% |
| Title matches anywhere in document | 5,250 | 1,050 |
| Full-text title match percentage | 87.50% | 87.50% |

The validation category-level results were:

| Category | Documents | Header match | Full-text match |
|---|---:|---:|---:|
| credit_note | 150 | 100.00% | 100.00% |
| invoice | 150 | 100.00% | 100.00% |
| packing_slip | 150 | 100.00% | 100.00% |
| purchase_order | 150 | 100.00% | 100.00% |
| quote | 150 | 0.00% | 0.00% |
| receipt | 150 | 100.00% | 100.00% |
| shipping_order | 150 | 100.00% | 100.00% |
| work_order | 150 | 100.00% | 100.00% |

The assessment identified a significant potential classification shortcut because seven of the eight validation categories contained their corresponding category phrase within the first 300 characters of every sampled document.

The quote category produced no exact category phrase matches under the implemented matching method. This does not establish that alternative quotation terminology or other category-specific indicators are absent.

Document titles are legitimate textual information available at prediction time. Nevertheless, frequent explicit category names may cause classifiers to rely heavily on title recognition rather than broader document semantics.

A title-masked validation ablation was subsequently completed to quantify model sensitivity to explicit category phrases. Results are documented below.

No dataset records were modified during this diagnostic assessment.

### Historical title-masked validation ablation

The following results come from earlier documentation. The [historical evidence review](reports/classical-evidence/README.md) explains the missing run records. The unified model validation campaign did not repeat this analysis.

The three frozen classical classifiers trained with seed 42 were evaluated on the same 1,200 validation documents under three conditions: original text, title masking within the first 300 characters, and full-text category phrase masking. No model was refitted and the held-out test loader was not invoked.

The label-independent, case-insensitive masking procedure covered all eight category names, plural forms, separator variations, and quotation terminology. Matches crossing the header boundary were included in header masking. This broader matching policy differs from the earlier exact category phrase assessment.

| Masking coverage | Header | Full text |
|---|---:|---:|
| Affected validation documents | 1,200 | 1,200 |
| Removed phrase occurrences | 1,269 | 3,361 |

| Model | Original accuracy / macro F1 | Header-masked accuracy / macro F1 | Full-text-masked accuracy / macro F1 |
|---|---:|---:|---:|
| Majority class | 12.50% / 2.78% | 12.50% / 2.78% | 12.50% / 2.78% |
| TF-IDF logistic regression | 100% / 100% | 100% / 100% | 100% / 100% |
| TF-IDF linear SVM | 100% / 100% | 100% / 100% | 100% / 100% |

All nine model-condition evaluations were completed, representing 10,800 predictions. Both TF-IDF models retained perfect validation classification across all eight categories under both masking conditions. The majority baseline retained 1,050 errors per condition.

The results indicate that the tested explicit category phrases were not necessary for correct classification on this validation subset. They do not establish independence from synthetic generation patterns, source-record similarity, other lexical shortcuts, or real-world document distributions. Full-text masking may also remove legitimate business terminology.

### Historical development confidence and challenging-case analysis

Original and full-text-masked predictions were compared using the same frozen models and validation records (7,200 predictions in total).

| Model | Mean top score: original | Mean top score: masked | Mean margin: original | Mean margin: masked |
|---|---:|---:|---:|---:|
| Majority class | 0.125000 | 0.125000 | 0.000000 | 0.000000 |
| TF-IDF logistic regression | 0.916424 | 0.838780 | 0.893722 | 0.792989 |
| TF-IDF linear SVM | 0.549811 | 0.449542 | 0.468442 | 0.350070 |

The margin is the difference between the two highest class scores. Logistic regression uses predicted probabilities without additional calibration; SVM uses softmax-normalized decision scores, which are not calibrated probabilities. Score changes should be interpreted within each model rather than as directly comparable confidence estimates across models.

Ten challenging validation cases per model and ten largest masking-related score drops per model were examined. The following findings were observed:

- Explicit category phrase masking reduced mean true-class scores by 0.077643 for logistic regression and 0.100269 for SVM without changing predicted labels. Category phrases therefore contributed to score strength even when classification accuracy remained unchanged.
- Invoice-versus-quote ambiguity recurred among the lowest-scoring correct predictions: six of ten logistic regression cases and four of ten SVM cases were invoices with quote as runner-up.
- The majority baseline produced tied class scores and 1,050 errors. Its selected challenging cases are not representative of the full error distribution.

The two TF-IDF models had no validation misclassifications, so challenging correct predictions were examined instead. Team review of these findings remains pending. No raw text or document identifiers were exported.

### Historical classical development experiment summary

All three classical models were evaluated using training seeds 17, 42, 73, 101, and 2025, with the same development sampling seed of 42 and the same dataset fingerprint. All 15 runs completed successfully. The majority baseline achieved mean validation accuracy 0.125 and macro F1 0.027778; both TF-IDF models achieved mean validation accuracy and macro F1 of 1.0. The observed standard deviation of these metrics was zero for each model. These are repeated training runs on a fixed development split, not independent dataset resampling experiments.

Earlier documentation described local storage outside Git and summaries without raw text. The original 15 run records and analysis outputs were unavailable for independent verification. The [unified model validation campaign](reports/model_comparison.json) reproduced the aggregate classical scores in new runs.

### Leakage prevention and feature controls

The project applies the following development controls:

- Preservation of official issuer-held-out partitions.
- Deterministic English-language sampling.
- Explicit per-category quota verification.
- Required-field and label validation.
- Duplicate document identifier detection.
- Exact duplicate text detection.
- Cross-partition issuer, identifier, and text overlap detection.
- Development-only near-duplicate assessment.
- Source and template overlap assessment.
- Document title shortcut assessment.
- Restriction of model inputs to `file_content`.
- Training-only fitting of learned preprocessing transformations.
- Deferral of test acquisition and evaluation until after model selection.
- Exclusion of raw document text and identifiers from public reports.

The classical model implementations maintain these feature and preprocessing boundaries, as verified by contribution-specific automated tests and validation-only experiments.

### Remaining quality and evaluation work

The following items remain pending:

- Team review of completed title-masked ablation and challenging-case findings.
- Further investigation of highly similar development documents where practical.
- Verification of underlying source-record independence where reliable identifiers are available.
- Review of source-license redistribution obligations.

The selected model produced zero validation and test errors, limiting direct error analysis.

## Bias and privacy

The dataset is synthetic and derived from four sample databases. It does not represent the complete diversity of operational business documents, jurisdictions, company vocabularies, languages, document layouts, or OCR quality.

The project focuses exclusively on English-language documents from eight selected categories. Therefore, the trained models should not be assumed to generalize to multilingual documents, scanned documents, handwritten documents, or unsupported business document categories.

The balanced experimental dataset assigns equal representation to each selected category. This supports controlled multiclass model comparison but does not necessarily reflect real-world document category frequencies.

Although the sampled development partitions contain no shared issuers, source database categories and individual template-related attributes recur across partitions. The near-duplicate assessment also identified residual textual similarity.

Explicit category phrases occur in 87.50% of the sampled training and validation documents. The completed masking experiments retained perfect TF-IDF validation accuracy but reduced prediction scores and margins. Recurring synthetic generation patterns and residual source or template similarity remain possible explanations for strong validation performance.

Synthetic fields can still resemble personal or confidential information. Employment and payslip categories are excluded.

The project confidentiality policy requires that reports contain no raw source-row values, submitted document text is not persisted or logged, and confidential uploads are prohibited.

The dataset is used as a controlled public stand-in for business document classification research and should not be interpreted as evidence of production readiness.

## Fingerprint

A reproducible development dataset fingerprint was generated after deterministic sampling of the training and validation partitions.

**Development dataset fingerprint (SHA-256):**

`834357c8aa1ffaea7284441f5979f9f077dc3918be3140d3b5ae89d721ba4a84`

Earlier project documentation reports this fingerprint for the development dataset and its associated sampling policy. The original sampled-record manifest was unavailable for the historical evidence review. The subsequent [dataset reproducibility verification](#dataset-reproducibility-verification) independently reproduced the fingerprint from the pinned source.

The fingerprint construction incorporates:

- Dataset repository identifier.
- Pinned dataset revision.
- English-language selection.
- Selected document categories.
- Official partition assignments.
- Sampling seed and deterministic sampling method.
- Selected development document identifiers.
- Development record provenance.
- Document text SHA-256 hashes.
- Training and validation record counts.
- Permitted model text column.
- Deferred held-out test sampling policy.

The same development fingerprint was observed during balanced dataset construction, quality verification, near-duplicate assessment, source and template assessment, title shortcut assessment, and classical development experiments.

The fingerprint does not require access to held-out test records and remains independent of final test acquisition.

Raw document identifiers and underlying document text are not included in public reports.

The [final report](reports/final.json) records test manifest SHA-256 `86040d2ddd3f1085c0dccbd93d653ace122f202969ce0e43288c70dfb72cae70`.

## Confidentiality statement

Confidential or personal production documents are not authorized for this project.

The publisher describes the training corpus as synthetic, which does not establish that every generated value is privacy-safe.

Reports, model cards, experiment summaries, and error analyses must be limited to aggregate statistics and appropriately redacted findings.

Raw dataset records, embedded PDFs, private identifiers, and cached Parquet files must not be committed to the project repository.

The application policy excludes persistence or logging of submitted document text.

The project is intended for academic experimentation using public synthetic business documents. Production deployment involving confidential business information would require additional privacy, security, licensing, robustness, and operational validation.
