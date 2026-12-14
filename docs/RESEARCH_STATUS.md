# Research Status

This document records the status of work completed in the previous local FACTLY 2.0 workspace at repository initialisation. It is not evidence that all source code, datasets or checkpoints have been copied into this GitHub repository.

## Implemented in the previous local workspace

### Text classification
- TextCNN and BiLSTM evaluated on ISOT.
- DistilBERT evaluated on ISOT, LIAR and X-FACT.
- Inference support was implemented for these checkpoints.

### Propagation graph classification
- UPFD GossipCop and PolitiFact datasets were prepared.
- Root GCN models were trained with dataset-specific feature choices.
- Inference was implemented for known UPFD graph IDs.

### Text–graph fusion
- News title embeddings were combined with frozen propagation graph embeddings.
- Test accuracy reported in the prior workspace: GossipCop 95.32%; PolitiFact 84.16%.
- This implementation uses titles and graph structure/features, not full article bodies or images.

### API
- FastAPI endpoints were tested locally for text, graph and fusion inference.

## Evaluation caveats

- ISOT uses random splitting and may contain topic/source confounding.
- LIAR is a difficult six-class task; current performance is modest.
- English is absent from current X-FACT splits. Bengali occurs in the zero-shot split, with weak performance.
- UPFD graph predictions are limited to graphs in the supported dataset; arbitrary new articles do not arrive with a known propagation graph.
- PolitiFact has a comparatively small training split and overfitting is a concern.
- Reported experiments were run with one seed. Avoid treating small metric differences as robust conclusions.
- Feature choices informed by test results must be disclosed as a model-selection limitation.

## Current GitHub work

- Added `scripts/audit_mmm_trend.py` to compare the official MMM-TREND workbook's candidate-image IDs against a local image directory.
- The audit follows the upstream benchmark image priority: CLIP best match → BLIP best match → candidate IDs 1–10. Exact filenames take precedence over extension-insensitive fallback; ambiguous matches are reported rather than guessed.
- The audit emits aggregate JSON, per-ID CSV, and a per-record selected-image manifest with coverage summaries by language and original authenticity label.
- Added `requirements-audit.txt`, unit/integration tests in `tests/test_mmm_trend_audit.py`, and a GitHub Actions workflow for Python checks.
- The synthetic four-record workbook integration test covers CLIP/BLIP/candidate fallback, record-level coverage, manifest generation, and image decoding. The latest GitHub Actions run passed. This validates the audit code path only, not the real MMM-TREND archive.
- Added dataset governance and an experiment plan in `experiments/MMM_TREND_IMAGE_PLAN.md`.
- Opened [issue #1](https://github.com/SunnyS315/Factly/issues/1) to track the real archive acceptance gate.
- The real MMM-TREND archive is still awaiting local download and has not been accepted or trained on.
- The upstream README links images for anonymous review but does not state a reuse licence; a standalone LICENSE file is not visible in the upstream repository root. Redistribution rights remain unverified, so dataset files/images must stay out of the public FACTLY repository unless explicit permission is confirmed.

## Pending work

- Reconcile and selectively port reviewed code from the local workspace into this clean repository.
- Add tests and dependency pinning.
- Validate the real MMM-TREND image archive and licensing.
- Implement image and image–text experiments only after the dataset acceptance gate passes.
- Evaluate with appropriate temporal/spatial protocols, multiple seeds, class-wise metrics and error analysis.

## Reporting rule

All published summaries must identify the dataset, split, task definition, metric, sample support and major limitations. Do not present research prototype predictions as authoritative fact checks.
