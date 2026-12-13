# Source Code Layout

- `api/`: FastAPI application and request/response schemas.
- `data/`: dataset readers, validation and preprocessing.
- `models/`: model architectures and reusable components.
- `training/`: training/evaluation entrypoints.
- `inference/`: predictor interfaces and inference utilities.

Keep training and inference code separate. Avoid machine-specific paths and import-time downloads.
