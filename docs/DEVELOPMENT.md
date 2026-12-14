# Development Guide

## Project boundaries

This repository is the clean FACTLY 2.0 collaboration repository. The earlier FACTLY repository and its artifacts are reference material and must remain untouched. Do not copy or overwrite old files or checkpoints without explicit review.

## Local environment

The current research workstation uses Windows, Python 3.13, PyTorch with CUDA 12.6 support, and an NVIDIA RTX 2050 with 4 GB VRAM. These details describe the current machine, not a requirement for every contributor.

PowerShell setup:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the reviewed application dependencies with `python -m pip install -r requirements.txt`.

Install PyTorch separately for your operating system and hardware using the official selector: https://pytorch.org/get-started/locally/

The current development workstation has PyTorch 2.14.1+cu126 and torchvision 0.29.1+cu126 on an NVIDIA RTX 2050. Do not copy that CUDA-specific build blindly to CPU-only machines or different CUDA configurations.

For the MMM-TREND archive audit, install the additional workbook dependency with `python -m pip install -r requirements-audit.txt`.

The local `requirements-win-py313-cu126.lock.txt` is an environment snapshot, not the team's generic install contract. Do not use it as a cross-platform requirements file.

Do not create a second conflicting environment or silently upgrade core ML packages.

## Existing local modules

The established local implementation has:
- Text inference for TextCNN, BiLSTM, DistilBERT (ISOT), DistilBERT (LIAR) and DistilBERT (X-FACT).
- UPFD graph inference using GossipCop SpaCy GCN and PolitiFact BERT GCN.
- Text–graph fusion inference using title embeddings and propagation graph embeddings.
- A FastAPI service with `POST /predict/text`, `POST /predict/graph` and `POST /predict/fusion`.

This repository is being initialised separately. These modules should be ported deliberately, reviewed, and tested; their mere presence in the previous local workspace does not mean they have already been copied here.

## Dataset boundaries

Raw files belong under `datasets/raw/<dataset_name>/` on the local machine. Processed outputs belong under `datasets/processed/<dataset_name>/`. Keep large data and media out of Git.

For each dataset, document:
- Official source and access date.
- Version, licence and usage restrictions.
- Original fields and label mapping.
- Official splits and any derived split methodology.
- Missing records, duplicates and preprocessing exclusions.
- Reproducible acquisition and preprocessing commands.

## Image–text branch acceptance gate

The proposed MMM-TREND dataset is pending local validation. Do not train or publish results until:
1. The official archive passes integrity checks.
2. Image IDs are matched against the official metadata.
3. Missing-image and duplicate rates are measured.
4. Labels and image-to-claim relationships are spot-checked.
5. Dataset and image licensing/redistribution restrictions are documented.

A Fake/Real news label is not an image-manipulation label. Image authenticity, image–claim relevance and news veracity must be treated as distinct targets.

## Reproducibility

Every experiment should record its dataset version, split, seed, model/checkpoint, preprocessing, hyperparameters, hardware, metrics and known limitations. Prefer multiple seeds and source/time-separated evaluations where feasible.

## API stability

Inspect the local API schemas and tests before changing request or response formats. Preserve existing endpoint semantics unless a versioned migration is planned.
