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
| MMM-TREND | Candidate image–text evidence analysis | Download and integrity validation pending |

## Rules

- Preserve source files and official labels.
- Never infer missing labels from filenames without confirming the dataset documentation.
- Record exact label mappings, missingness and split membership.
- Keep raw and processed data separate.
- Respect licences, access restrictions, privacy and platform terms.
- Do not push raw images or dataset archives to this repository by default.
