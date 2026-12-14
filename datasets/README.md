# Dataset Layout and Governance

The Git repository stores dataset documentation and scripts, not bulk datasets.

## Local layout

```text
datasets/
  raw/
    <dataset_name>/
  processed/
    <dataset_name>/
  README.md
```

## Dataset register

| Dataset | Intended use | Local status at project handover |
|---|---|---|
| ISOT | Binary text classification | Prepared in previous local workspace |
| LIAR | Six-way claim verification | Prepared in previous local workspace |
| X-FACT | Multilingual/multiclass claim verification | Prepared in previous local workspace |
| FakeNewsNet | News metadata and source mapping | Metadata/repository available; full article/media access limited |
| UPFD | Social propagation graphs | GossipCop and PolitiFact prepared in previous local workspace |
| Fakeddit | Multimodal social-media misinformation | Metadata downloaded; individual image URLs may be unavailable |
| MMM-TREND | News veracity prediction using candidate images and text/image matching | Official metadata/image archive selected; local download and audit pending |

## MMM-TREND source specification

The official repository documents:
- 30,115 news/claim instances with Real/Fake authenticity labels.
- English and eight Indian languages.
- The workbook `data/complete_dataset_v1.2.xlsx`, sheet `Complete-Dataset`.
- One record per row; the `File` field identifies the instance.
- Candidate-image fields `Image 1 ID` through `Image 10 ID`.
- `Best Match Image (BLIP)` and `Best Match Image (CLIP)` fields.
- Image files stored separately in a folder named `images/`; filenames correspond to candidate-image IDs.
- Article bodies for 22,849 instances; title and summary are available for the remaining records.
- Official temporal and spatial benchmark protocols.

Official source: https://github.com/elephant-trunks/MMM-TREND

### Important target-definition distinction

`Authenticity` is the veracity label of the news/claim record. It is **not** a label saying that the candidate photograph itself is authentic or manipulated. The image-only experiment will investigate whether candidate visual evidence helps predict the record's news veracity. The text–image experiment will additionally test image–claim consistency. These are distinct tasks and must be reported separately.

The source README states that original labels were consolidated as True/Real → `Real` and False/Fake → `Fake`. Records originally marked “Maybe Real” or “Maybe Fake” were assigned to the minority class of their year-quarter. This label-processing rule must be disclosed in analysis because it can introduce label uncertainty.

### Licensing and redistribution caution

The upstream README provides an anonymous-review link for the image archive, but it does not state a specific reuse licence for the image files. The visible upstream repository root lists the data/code/readme/requirements entries and does not show a standalone `LICENSE` file. This does **not** establish that research use is prohibited; it means we have not verified an open licence or redistribution permission for the images.

Until the dataset authors or source terms clarify the rights:
- Keep downloaded workbook, article text and images local.
- Do not commit or redistribute the image archive or individual images in this public repository.
- Do not package images in a public model/demo.
- Preserve source attribution and seek written clarification before any redistribution or public release of derived media.

Download availability is not the same as permission to redistribute.

### Required local layout

```text
datasets/raw/mmm_trend/
  repository/
    data/
      complete_dataset_v1.2.xlsx
      articles_text/
  images/
```

Do not commit the workbook, article bodies, images, or image archives to Git unless their terms explicitly permit redistribution and the project lead approves.

### Acceptance gate

Before training, run `scripts/audit_mmm_trend.py` and review both generated reports. The archive is accepted only after:
1. The workbook schema and expected row count are checked.
2. Candidate-image IDs are matched against actual local image filenames.
3. Missing-reference and record-level image coverage are measured.
4. Image files are decode-checked for corruption.
5. Duplicate files and filename collisions are assessed.
6. Label distributions, date coverage and best-match fields are inspected.
7. A human spot-check confirms candidate images are plausibly linked to the corresponding records.
8. Dataset and image usage/redistribution terms are documented.

A successful script run is not by itself proof that the dataset is suitable. A human spot-check and rights review are required.

## Rules

- Preserve source files and official labels.
- Never infer missing labels from filenames without confirming the dataset documentation.
- Record exact label mappings, missingness and split membership.
- Keep raw and processed data separate.
- Respect licences, access restrictions, privacy and platform terms.
- Do not push raw images or dataset archives to this repository by default.
