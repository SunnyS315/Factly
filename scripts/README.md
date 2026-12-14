# Scripts

Place reproducible command-line utilities here, such as dataset audits, preprocessing entrypoints, evaluation runners and model conversion tools.

## MMM-TREND image archive audit

The initial validation tool is `audit_mmm_trend.py`. It reads the official workbook sheet `Complete-Dataset`, scans the extracted image directory recursively, and checks candidate-image ID alignment.

Install audit dependencies in your project environment if they are missing:

```powershell
pip install pandas openpyxl pillow
```

Run a first-pass audit from the repository root:

```powershell
python scripts/audit_mmm_trend.py --metadata datasets/raw/mmm_trend/repository/data/complete_dataset_v1.2.xlsx --images-dir datasets/raw/mmm_trend/images --output-dir reports/mmm_trend
```

Then run the slower file-integrity and duplicate checks:

```powershell
python scripts/audit_mmm_trend.py --metadata datasets/raw/mmm_trend/repository/data/complete_dataset_v1.2.xlsx --images-dir datasets/raw/mmm_trend/images --output-dir reports/mmm_trend --verify-images --hash-duplicates
```

The script writes:
- `reports/mmm_trend/mmm_trend_audit.json`: aggregate counts, image coverage, missing IDs, label counts, date range, best-match checks, and optional integrity/duplicate details.
- `reports/mmm_trend/mmm_trend_image_id_audit.csv`: one row per distinct candidate image ID with its metadata reference count and local match status.

The tool is read-only with respect to source data. It does not change labels, rename images, or train a model. Keep generated reports out of Git if they expose restricted paths or source information.

Scripts should accept paths/configuration as arguments rather than embedding machine-specific absolute paths.
