# FACTLY 2.0

**Multimodal Misinformation Detection and Verification System**

FACTLY 2.0 is a research prototype for studying misinformation through multiple evidence channels. The project currently contains text-based classification, social-propagation graph classification, and text–graph fusion experiments. An image–text branch is planned and will be added only after its dataset has passed integrity, matching, and licensing checks.

## Current research modules

| Module | Scope | Status |
|---|---|---|
| Text classification | TextCNN, BiLSTM, DistilBERT across ISOT, LIAR and X-FACT | Implemented; dataset-specific limitations documented |
| Propagation graphs | UPFD GossipCop and PolitiFact using GCN models | Implemented |
| Text–graph fusion | News title embeddings combined with propagation graph embeddings | Implemented |
| Image–text analysis | Candidate image features and claim–image consistency | Planned; dataset validation pending |
| API | FastAPI inference endpoints for text, graph and fusion | Implemented |

## Important research notes

- ISOT results use a random split and may be affected by topic/source confounding. They do not establish real-world generalisation.
- LIAR is a six-way fact-checking dataset; current DistilBERT performance is modest.
- English is not present in current X-FACT splits. Bengali is represented in the zero-shot split, where current results are weak.
- UPFD graph inference operates on known dataset graphs. It does not generate a propagation graph for an arbitrary new article.
- Current fusion uses news titles and graph information, not full article bodies or images.
- Reported results are experimental and currently based on a single seed. Consult experiment reports before quoting metrics.

## Repository structure

```text
configs/                  Experiment and model configuration
datasets/
  raw/                    Local raw datasets (not committed)
  processed/              Local processed datasets (not committed)
docs/                     Research, setup and contribution documentation
experiments/              Experiment plans and protocols
notebooks/                Exploratory notebooks
reports/                  Evaluation reports and model cards
results/                  Lightweight result summaries only
scripts/                  Reproducibility and validation scripts
src/
  api/                    FastAPI application
  data/                   Dataset loading and preprocessing
  inference/              Model inference interfaces
  models/                 Model architectures
  training/               Training and evaluation pipelines
tests/                    Automated tests
```

## Setup

The current development environment uses Python 3.13. The repository's `requirements.txt` contains the reviewed direct application dependencies. PyTorch must be installed separately for each contributor's operating system and hardware.

For Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install PyTorch and (where required) torchvision using the official hardware-specific selector: https://pytorch.org/get-started/locally/

The current development workstation uses PyTorch 2.14.1+cu126 and torchvision 0.29.1+cu126 with an NVIDIA RTX 2050. These CUDA-specific wheels are not a universal requirement.

For the MMM-TREND Excel/image audit, install the additional dependency set with `python -m pip install -r requirements-audit.txt`.

Do not commit local virtual environments, raw datasets, trained checkpoints, credentials, or large generated artifacts.

## Data policy

Datasets must be obtained from official sources and used under their applicable terms. This repository should contain dataset acquisition notes, schemas, preprocessing scripts, and small metadata files where permitted—not copies of restricted datasets or image archives.

The proposed MMM-TREND image–text data is not yet accepted into the project. It must pass archive integrity, image-ID matching, coverage, duplicate, label, visual spot-check, and rights checks before training.

## API

The existing local inference service exposes:

- `POST /predict/text`
- `POST /predict/graph`
- `POST /predict/fusion`

Consult `docs/DEVELOPMENT.md` before changing inference contracts.

## Team

- **Sunny Kumar Srivastava** — Project lead and repository owner (@SunnyS315)
- **Vishwajeet Raj** — @Vishwajeet18legend
- **Shashikant Raushan** — @shashi-kant-raushan
- **Nihal Shrivastav** — @NihalShrivastav
- **Sumit Sinha** — @s3mitt

Initial collaborator permissions should be Write. Specific module ownership will be assigned as the team agrees on responsibilities.

## Contribution workflow

1. Create a feature branch from `main`.
2. Keep changes focused and include tests or validation evidence.
3. Do not commit datasets, checkpoints, secrets, or local environment files.
4. Open a pull request with a concise summary, testing details, and research limitations.
5. Merge to `main` only after review.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Disclaimer

FACTLY 2.0 is a research prototype, not an authoritative fact-checking service. A model prediction is not proof that a claim is true or false. Interpret outputs with source context, model limitations, and human verification.
