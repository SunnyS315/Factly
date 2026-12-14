# MMM-TREND Image Branch — Experiment Plan

## 1. Research task and target

The target is the **news/claim record's veracity**, using the dataset's `Authenticity` field (`Real` / `Fake`). It is not a classification of whether the photograph itself is genuine, edited, or synthetic.

The branch will have two separately reported experiments:

1. **Image-only veracity baseline:** predict the record's Real/Fake label from its associated candidate image.
2. **Text–image veracity baseline:** combine the claim/article text with the associated image and predict the same record-level label.

Image–claim relevance is a related evidence signal, but it is not interchangeable with news veracity. Any relevance-specific analysis must be reported as a distinct task.

## 2. Source-defined data and matching

Official source: https://github.com/elephant-trunks/MMM-TREND

The repository README documents 30,115 records, the `Complete-Dataset` workbook sheet, ten candidate-image ID columns, BLIP/CLIP best-match columns, and a separate `images/` directory. Article bodies are available for 22,849 records; the remaining records have title and summary text.

The official benchmark loader selects the first resolvable image in this order:
1. `Best Match Image (CLIP)`
2. `Best Match Image (BLIP)`
3. `Image 1 ID` through `Image 10 ID`

The original benchmark substitutes a black 224×224 image when no candidate image resolves. We will document and reproduce this as a reference setting only if needed, and also report a separate image-present evaluation so missing-image handling cannot hide weak coverage.

## 3. Label handling

The README documents True/Real → `Real` and False/Fake → `Fake`; it says uncertain “Maybe Real” / “Maybe Fake” instances are assigned to the minority class of their year-quarter.

The official benchmark loader additionally maps `Problematic` to fake and applies its quarter-level minority-class assignment to any remaining unrecognised labels. Before training, inspect the actual raw label values and reconcile the README description with the executable benchmark code. Preserve the original `Authenticity` value and store any derived label in a separate column. Do not silently overwrite source labels.

## 4. First model choice

Start with **frozen CLIP ViT-B/32 image features (512 dimensions) plus a small MLP classifier**.

Why:
- It follows one of the dataset's own published image baselines.
- The encoder remains frozen; only a small classifier head is trained.
- Feature caching avoids repeatedly running the vision encoder during each epoch.
- It is more appropriate for the RTX 2050 4 GB VRAM limit than starting with Qwen2-VL-2B.

After the image-only baseline is stable, test a CLIP text–image baseline by concatenating frozen CLIP image and text features. Do not start with Qwen2-VL-2B. BLIP can be a later comparison if resources and results justify it.

## 5. Reference evaluation protocol

Use the dataset's documented protocols rather than inventing a random split:

### Temporal 2024
- Training: records dated through 2023-Q4.
- Validation: 10% of training records, seed 2378.
- Test: each 2024 quarter separately.
- Reference decision threshold: 0.30 for image and text–image models.
- Early stopping: validation Macro-F1 at the reference threshold.

### Spatial
- Leave one region out at a time (R1–R4).
- Pan-India and International records remain in training, as specified in the source README.

The upstream baseline implementation specifies a 384-unit MLP head, dropout 0.2, BCE loss, Adam learning rate 2e-5, weight decay 5e-5, batch size 64, maximum 50 epochs, and patience 5. These are reference settings, not guaranteed optimal settings for our hardware or implementation. Adapt batch size and extraction chunk size to VRAM while preserving data splits and reporting all deviations.

## 6. Archive acceptance gate

No model training begins until the real downloaded archive passes:
- workbook schema and record-count checks;
- candidate ID ↔ local filename matching;
- reference-level and record-level image coverage calculations;
- image decode/corruption checks;
- duplicate and filename-collision analysis;
- label/date/best-match consistency checks;
- manual inspection of randomly sampled record/image pairs;
- review of dataset and image-use terms.

The audit utility is `scripts/audit_mmm_trend.py`. It emits a JSON summary, a CSV of per-ID matches, and a per-record selected-image manifest using the same CLIP → BLIP → candidate 1–10 priority as the upstream benchmark. Exact filenames are preferred; ambiguous matches are left unresolved rather than guessed. It was initially smoke-tested with a small synthetic workbook and image folder; **the actual MMM-TREND archive has not yet been audited**.

## 7. Reporting requirements

Report, at minimum:
- sample counts and class counts for every split/quarter/region;
- image-present coverage and missing-image handling;
- Macro-F1, accuracy, class-wise F1, confusion matrix and ROC-AUC where meaningful;
- threshold and validation-selection method;
- random seed and model/checkpoint details;
- results on the full reference cohort and image-present subset;
- limitations caused by label consolidation, missing images, source/domain bias and single-seed evaluation.

Never claim that an image-only model detects manipulated photographs unless a separate image-authenticity dataset and task are used.
