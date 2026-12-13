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

## Pending work

- Reconcile and selectively port reviewed code from the local workspace into this clean repository.
- Add tests and dependency pinning.
- Validate the proposed MMM-TREND image archive and licensing.
- Implement image and image–text experiments only after the dataset acceptance gate passes.
- Evaluate with appropriate splits, multiple seeds, class-wise metrics and error analysis.

## Reporting rule

All published summaries must identify the dataset, split, task definition, metric, sample support and major limitations. Do not present research prototype predictions as authoritative fact checks.
