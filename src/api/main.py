
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.factly_predictor import FactlyPredictor


# --------------------------------------------------
# APPLICATION INITIALIZATION
# --------------------------------------------------

app = FastAPI(
    title="FACTLY 2.0 API",
    description=(
        "Misinformation detection using text classification, "
        "propagation graph analysis and text-graph fusion."
    ),
    version="2.0.0",
)

# One shared predictor instance.
# Individual models are loaded lazily when requested.
factly = FactlyPredictor()


# --------------------------------------------------
# REQUEST SCHEMAS
# --------------------------------------------------

class TextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="News article or claim text.",
    )

    model_name: Literal[
        "textcnn",
        "bilstm",
        "distilbert",
        "liar",
        "xfact",
    ] = "distilbert"


class GraphRequest(BaseModel):
    dataset: Literal["gossipcop", "politifact"]
    graph_id: int = Field(..., ge=0)


class FusionRequest(BaseModel):
    dataset: Literal["gossipcop", "politifact"]
    graph_id: int = Field(..., ge=0)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "system": "FACTLY 2.0",
        "message": "Misinformation Detection API is running.",
        "version": "2.0.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "system": "FACTLY 2.0",
    }


# --------------------------------------------------
# TEXT PREDICTION
# --------------------------------------------------

@app.post("/predict/text")
def predict_text(request: TextRequest):

    try:
        result = factly.predict(
            mode="text",
            text=request.text,
            model_name=request.model_name,
        )

        return {
            "status": "success",
            "result": result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Text prediction failed. Check the server logs.",
        )


# --------------------------------------------------
# GRAPH PREDICTION
# --------------------------------------------------

@app.post("/predict/graph")
def predict_graph(request: GraphRequest):

    try:
        result = factly.predict(
            mode="graph",
            dataset=request.dataset,
            graph_id=request.graph_id,
        )

        return {
            "status": "success",
            "result": result,
        }

    except (ValueError, IndexError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Graph prediction failed. Check the server logs.",
        )


# --------------------------------------------------
# TEXT + GRAPH FUSION
# --------------------------------------------------

@app.post("/predict/fusion")
def predict_fusion(request: FusionRequest):

    try:
        result = factly.predict(
            mode="fusion",
            dataset=request.dataset,
            graph_id=request.graph_id,
        )

        return {
            "status": "success",
            "result": result,
        }

    except (ValueError, IndexError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Fusion prediction failed. Check the server logs.",
        )
