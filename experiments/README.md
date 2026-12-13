# Experiments

Create one folder per experiment family. Each experiment record should include:
- Research question and hypothesis.
- Dataset/version and exact split.
- Preprocessing and label mapping.
- Model architecture and checkpoint provenance.
- Hyperparameters, seed and hardware.
- Metrics with per-class support and confusion matrix.
- Error analysis and known limitations.
- Commands needed to reproduce the run.

Never select a final model solely from test-set performance. Use validation data for model selection and keep test data for final reporting.
