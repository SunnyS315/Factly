# Contributing to FACTLY 2.0

Thanks for contributing. The project is a research prototype, so reproducibility, careful dataset handling and honest reporting are essential.

## Workflow

1. Pull the latest `main` branch.
2. Create a focused branch, for example `feature/image-data-audit` or `fix/api-validation`.
3. Make a small, logically grouped change.
4. Run relevant checks and record the commands and outcomes.
5. Open a pull request against `main`.
6. Request review before merging.

Do not push experimental work directly to `main` unless the project lead explicitly asks you to.

## Required in pull requests

- Purpose and summary of the change.
- Files or modules affected.
- Dataset/model/configuration changes, if any.
- Tests or validation performed.
- Known limitations and risks.
- Screenshots or example requests for API/UI changes, where useful.

## Data and model-artifact policy

Never commit:
- Raw or processed datasets unless redistribution is explicitly permitted and approved.
- Image archives, downloaded social-media content, or large media files.
- Model checkpoints, virtual environments, caches, or generated binaries.
- API keys, tokens, passwords, private keys, or personal information.

Commit dataset documentation, acquisition instructions, schemas, preprocessing code and lightweight aggregate evaluation reports where licensing permits.

## Research integrity

- Do not change official labels silently.
- Preserve original train/validation/test splits where provided.
- Record random seeds and configuration details.
- Report per-class metrics and class support, not accuracy alone.
- Distinguish in-distribution, out-of-distribution and zero-shot results.
- Do not claim generalisation from a single random split.
- Do not describe image authenticity and image–claim relevance as the same task.
- Do not claim a module is implemented until its code and evaluation have been verified.

## Code conventions

- Prefer clear, typed functions with explicit inputs and outputs.
- Keep data loading, model code, training and inference separate.
- Avoid hard-coded machine-specific paths.
- Add tests for preprocessing, label mapping and inference contracts.
- Keep secrets in environment variables and document required names in `.env.example` only.

## Questions

Open a GitHub issue with the `question` label or discuss it with the project lead.
