# ATLAS

**Intelligent Data Quality & Data Mapping Platform**

ATLAS is a local-first data integration and quality workspace. It ingests business source files, profiles fields, maps them to a shared target schema, applies approved cleaning operations, executes configurable quality checks, flags statistical outliers for review, and produces traceable outputs.

## Problem statement

Business systems rarely agree on column names, formats, or quality standards. An e-commerce export may use `cust_id` and `city_name`, a CRM export may use `customer_id` and `city`, and a payment export may use `user_id` and `location`. Analysts need a safe way to inspect each source, build a repeatable target mapping, investigate exceptions, and deliver standardized records without losing the original data.

ATLAS demonstrates that workflow with modular Python processing and a local SQLite store. It does not require a cloud account, external API, or API key.

## Features

- **Data ingestion:** Upload multiple CSV, XLSX, or XLS files, each up to 100 MB. Files are format-checked, assigned UUIDs, stored unchanged under generated names, and listed with metadata and a 100-row preview. Remove a dataset with an explicit confirmation.
- **Synthetic demo data:** Load three reproducible customer sources with 5,000 rows each and 4,500 common customer IDs.
- **Data profiler:** Inspect missing values, missing percentages, distinct values, duplicate rows, inferred types, numeric summaries, common values, and likely invalid email, phone, date, and numeric values. Includes interactive charts and column inspection.
- **Target schema management:** Use the built-in Customer Standard schema or create a schema with field names, types, required flags, and defaults.
- **Source-to-target mapping:** Select source fields, review alias/similarity suggestions, apply transformations and type conversions, preview the new target DataFrame, inspect failed conversions, and save reusable SQLite templates.
- **Cross-source integration:** Append mapped runs using the same target schema. Optionally include `source_dataset` and `source_dataset_id` provenance columns. Conflicting or duplicate business records remain visible for review.
- **Cleaning studio:** Preview duplicate handling, missing-value strategies, formatting, phone/email/date normalization, and case-insensitive value mappings. An explicit approval is required before each new cleaned output is saved.
- **Quality rules:** Create, enable, disable, and execute completeness, uniqueness, validity, consistency, referential integrity, and configurable custom checks. Rules never use `eval()`.
- **Quality scoring:** Calculate completeness, uniqueness, validity, and consistency from actual record-level rule results. Unevaluated dimensions remain not evaluated and are omitted from the overall average.
- **Anomaly detection:** Run IQR, Z-score, or Isolation Forest against numerical columns. Review each result as an actual anomaly or an acceptable unusual observation. ATLAS never removes an anomaly automatically.
- **Validation & reports:** Compare source and processed versions, inspect unresolved rule failures, mapping coverage, conversion failures, missing and duplicate counts, and anomaly findings. Export CSV and Excel data, profiles, checks, anomaly reports, processing summaries, and a multi-sheet quality workbook.
- **Audit history and settings:** Review upload, schema, mapping, cleaning, quality, anomaly, export, and settings events. Configure approved city values and the default date format.

## Technology stack

| Area | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Data processing | Pandas, NumPy |
| Persistence | SQLite through Python `sqlite3` |
| User interface | Streamlit |
| Charts | Plotly |
| Excel | OpenPyXL, xlrd |
| Anomaly detection | Scikit-learn Isolation Forest |
| Tests | pytest |

## Architecture

```text
app.py                       Streamlit shell and navigation
pages/                       Overview and workflow views
modules/                     Ingestion, profiling, mapping, cleaning, validation,
                             scoring, anomaly detection, storage, and reporting
database/db.py               SQLite schema, migrations, and parameterized operations
config/                      Customer target schema and starter rule definitions
scripts/                      Reproducible sample-data generator
data/sample/                  Synthetic source CSV files (tracked)
data/raw/                     Immutable uploaded source files (ignored by Git)
data/processed/               Run-keyed derived CSV files (ignored by Git)
tests/                        Unit and end-to-end workflow tests
```

At startup, ATLAS creates the SQLite tables and indexes. Upload parsing validates the file before writing. The source bytes are saved with an opaque UUID filename; later operations load a fresh DataFrame from the saved bytes. Mapping, cleaning, validation, and anomaly runs receive UUIDs and write metadata to `processing_runs` and `audit_logs`. Derived frames are saved separately from raw inputs, with type metadata to preserve identifiers and literal values when reopened.

SQLite tables cover datasets, source fields, target schemas and fields, mapping templates, field mappings, transformation rules, quality rules, processing runs, validation results, cleaning logs, anomaly records, audit logs, and workspace settings. Foreign keys are enabled and user values are passed through parameterized SQL.

## Data processing workflow

1. Upload source files or load the bundled sample sources from **Data Ingestion**.
2. Choose a source in **Data Profiler** and review its structure and quality signals.
3. In **Mapping Center**, choose a target schema and map source fields. Each target record is built by selecting actual source columns, applying the selected transformation, and converting to the target type.
4. Save templates for source structures that will be reused. Map each source separately, then combine compatible mapping runs into one standardized output.
5. Use **Cleaning Studio** to preview and approve a cleaning operation. Each approved operation creates a new run; it does not change its parent input.
6. Configure checks in **Quality Rules**, execute them on a source or processed version, and review failed record IDs and explanations.
7. Use **Anomaly Detection** to flag numerical observations and record a human classification.
8. Compare versions, export results, and inspect the run history in **Validation & Reports** and **Audit History**.

## Mapping behavior

The built-in Customer Standard target contains `customer_id`, `full_name`, `email_address`, `phone_number`, `city`, `created_date`, and `lifetime_value`. Mapping suggestions use normalized names, explicit business aliases, and similarity scoring. Users can change every suggested assignment.

Supported per-field operations include trim, lowercase, uppercase, proper case, date standardization, integer/float conversion, city standardization with optional JSON aliases, and default values. Target data-type conversion runs after the selected text/value transformation. Failed values are reported with source row, target field, original value, stage, and explanation; failed values become missing in the output rather than being silently coerced.

The **Combine standardized sources** action appends mapped outputs that share the same target schema. It can add source name and source dataset ID columns to preserve provenance. It does not perform record survivorship or automatically merge rows with matching customer IDs; use the duplicate tools to review those records explicitly.

## CSV types and date interpretation

CSV files are read as text first. Empty fields become missing values, while literal strings such as `NA`, `NULL`, and `N/A` remain text. Common identifier headers such as `customer_id`, `userId`, `phone_no`, and `zip_code` stay as text, including leading zeros. Columns containing leading-zero numbers also stay as text. Other columns containing only whole numbers use exact nullable integers when they fit in 64 bits. Larger integers remain text. Ordinary decimal columns remain numeric for profiling and anomaly detection. Values that cannot be represented safely as numbers stay as text. Excel parsing retains its existing workbook type handling.

Automatic date parsing accepts year-first dates, ISO timestamps, dates with named months, and numeric dates whose day and month order is unambiguous. A date such as `04/05/2024` is flagged as ambiguous. Select `DD/MM/YYYY` or `MM/DD/YYYY` in the mapping or validation configuration to resolve it. Invalid dates and numeric values without an explicit matching format are rejected and reported. Compact numeric dates such as `20240131` require an explicit format such as `%Y%m%d` when calling the processing API. Native Excel date cells retain their calendar date.

## Data quality scoring

For each dimension, ATLAS intersects the pass masks for all enabled, applicable rules in that category:

- **Completeness:** records passing all evaluated completeness checks ÷ records evaluated × 100.
- **Uniqueness:** records passing all evaluated uniqueness checks ÷ records evaluated × 100.
- **Validity:** records passing all evaluated validity checks ÷ records evaluated × 100.
- **Consistency:** records passing all evaluated consistency and referential-integrity checks ÷ records evaluated × 100.
- **Overall score:** arithmetic mean of evaluated dimension scores. A dimension with no applicable checks is shown as **Not evaluated** and omitted.

The rule pass percentage is a separate calculation: passed rule-record evaluations ÷ all rule-record evaluations. Affected record counts are shown separately and deduplicated by row for the execution summary. Scores describe the enabled rules and current dataset version; they do not certify that a dataset is universally clean.

## Sample data

The bundled files are:

- `ecommerce_customers.csv`: `cust_id`, `cust_name`, `email`, `phone_no`, `city_name`, `signup_date`, `total_spend`.
- `crm_customers.csv`: `customer_id`, `customer_name`, `email_address`, `mobile`, `city`, `created_at`, `account_value`.
- `payment_customers.csv`: `user_id`, `name`, `user_email`, `contact`, `location`, `first_seen`, `transaction_amount`.

Each file has 5,000 rows. The first 4,500 IDs are shared; the remaining 500 are source-specific. All records are synthetic and generated with a fixed NumPy seed. Intentional issues include exact duplicate records, duplicate IDs, missing email and phone values, malformed emails, mixed capitalization, extra whitespace, inconsistent city names, several date formats, non-numeric amount strings, and unusually high or negative numerical values. These are demo data only and do not represent real customers or company results.

Regenerate the sample files with:

```powershell
python scripts\generate_sample_data.py
```

## Installation (Windows)

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If only Python 3.13 is installed, use `py -3.13` in the first command. If PowerShell blocks virtual-environment activation, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run ATLAS

```powershell
streamlit run app.py
```

The application opens at the local URL printed by Streamlit. Choose **Data Ingestion** and select **Load sample datasets** to populate the local workspace.

## Testing

Run all unit and workflow tests with:

```powershell
python -m pytest -q
```

The suite covers CSV/XLSX ingestion, invalid/empty files and size checks, raw-file preservation, metadata and audit persistence, sample reproducibility and source overlap, profiling edge cases, actual source-to-target transformations and type failures, mapping templates, duplicate and missing-value operations, quality rules and referential integrity, quality scoring, IQR/Z-score/Isolation Forest, review-state persistence, report export, and a three-source customer mapping/validation workflow.

## Screenshots

The following screens use the bundled synthetic customer sources.

### Overview

![ATLAS overview with three sample sources](assets/screenshots/overview.png)

### Data Profiler

![ATLAS column profiling view](assets/screenshots/profiler.png)

### Mapping Center

![ATLAS source-to-target mapping view](assets/screenshots/mapping.png)

## Current scope and limitations

- Cross-source integration appends standardized rows and preserves optional provenance. It does not infer a survivorship policy or merge same-ID customers into one master record.
- Each target field currently supports one selected transformation before type conversion. Multi-step transformation chains and lookup joins are future enhancements.
- Mapping templates require the same source column names; column order may differ.
- Quality rules are scoped to a source dataset or target schema. Assign older unscoped rules in **Quality Rules** before using them. Dataset-scoped rules apply to single-source versions and are translated through the mapping. Use schema-scoped rules for combined outputs.
- All files and metadata remain in the local project workspace. The ignored SQLite DB and raw/processed data are not included in Git by default.

## Data integrity and operational policies

- Mapping previews report conversion failures. Generation requires every mandatory target field to have a source assignment or valid default. Numeric conversion operations must agree with the declared target type. Integer targets use signed 64-bit values, with overflow reported.
- Processing runs record their input datasets or parent runs. Combined outputs retain every input. Validation aligns original source names to target names without applying transformations or defaults to the baseline.
- Quality scores average the evaluated dimensions. The interface displays a comparable score only when all selected checks evaluated all records on both sides of a comparison. Coverage is the number of evaluated rule-record pairs divided by the number of configured rule-record pairs. Empty datasets and missing checks have no comparable score. The legacy `overall_score` API value can be provisional; use `comparable_overall_score` and `evaluated_coverage_pct` for reporting.
- CSV and Excel downloads prefix formula-like text with an apostrophe, including text with leading whitespace or control characters. Native numeric values remain numeric. Excel encodes XML-incompatible control characters as visible Unicode escapes. Stored datasets remain unchanged.
- Permanent source deletion removes its raw file, dependent runs and their output/type files, scoped rules and rules referencing that source. Other source files remain. Related audit details are removed and a minimal deletion event retains the dataset ID and removed-run count. Independent templates and schema rules remain. There is no archival mode.
- File operations use recovery markers. Interrupted operations are recovered on startup after a 24-hour grace period. An incomplete historical lineage blocks deletion until it can be resolved safely. Preserve a workspace backup before investigating such history.
- SQLite migrations create an integrity-checked backup in `database/backups/` before changing an existing database. Backups, filesystem remnants and SQLite free pages may retain sensitive data. Deletion is not secure erasure. Manage backup retention and storage access according to your environment.

## Initialize Git locally

```powershell
git init
git add .
git commit -m "Build ATLAS data quality platform"
```

Add a GitHub remote when you are ready to publish the repository.
