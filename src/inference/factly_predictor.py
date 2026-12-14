
from src.inference.text_predictor import TextPredictor
from src.inference.graph_predictor import GraphPredictor
from src.inference.fusion_predictor import FusionPredictor


class FactlyPredictor:
    """
    Central inference controller for FACTLY 2.0.

    Supported modes:
        1. text
        2. graph
        3. fusion

    Models are loaded only when first requested.
    """

    TEXT_MODELS = {
        "textcnn",
        "bilstm",
        "distilbert",
        "liar",
        "xfact",
    }

    GRAPH_DATASETS = {
        "gossipcop",
        "politifact",
    }

    def __init__(self, device=None):
        self.device = device

        # Lazy-loaded predictors
        self.text_predictors = {}
        self.graph_predictor = None
        self.fusion_predictor = None

    def _get_text_predictor(self, model_name):
        model_name = model_name.lower().strip()

        if model_name not in self.TEXT_MODELS:
            raise ValueError(
                f"Unsupported text model: {model_name}. "
                f"Available models: {sorted(self.TEXT_MODELS)}"
            )

        if model_name not in self.text_predictors:
            self.text_predictors[model_name] = TextPredictor(
                model_name=model_name,
                device=self.device,
            )

        return self.text_predictors[model_name]

    def _get_graph_predictor(self):
        if self.graph_predictor is None:
            self.graph_predictor = GraphPredictor()

        return self.graph_predictor

    def _get_fusion_predictor(self):
        if self.fusion_predictor is None:
            self.fusion_predictor = FusionPredictor()

        return self.fusion_predictor

    def predict_text(self, text, model_name="distilbert"):
        """
        Predict misinformation from article text or a claim.

        Models:
            textcnn, bilstm, distilbert, liar, xfact
        """

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide non-empty text.")

        predictor = self._get_text_predictor(model_name)

        result = predictor.predict(text)

        result["system"] = "FACTLY 2.0"
        result["inference_mode"] = "text"

        return result

    def predict_graph(self, dataset, graph_id):
        """
        Predict misinformation using an existing UPFD propagation graph.

        Supported datasets:
            gossipcop, politifact
        """

        dataset = dataset.lower().strip()

        if dataset not in self.GRAPH_DATASETS:
            raise ValueError(
                "Dataset must be 'gossipcop' or 'politifact'."
            )

        predictor = self._get_graph_predictor()

        result = predictor.predict(dataset, graph_id)

        result["system"] = "FACTLY 2.0"
        result["inference_mode"] = "graph"

        return result

    def predict_fusion(self, dataset, graph_id):
        """
        Predict misinformation using text + graph fusion.

        Requires an indexed news title and its corresponding
        UPFD propagation graph.
        """

        dataset = dataset.lower().strip()

        if dataset not in self.GRAPH_DATASETS:
            raise ValueError(
                "Dataset must be 'gossipcop' or 'politifact'."
            )

        predictor = self._get_fusion_predictor()

        result = predictor.predict(dataset, graph_id)

        result["system"] = "FACTLY 2.0"
        result["inference_mode"] = "fusion"

        return result

    def predict(self, mode, **kwargs):
        """
        Unified entry point.

        Examples:

        predict(
            mode="text",
            text="Some news article...",
            model_name="distilbert"
        )

        predict(
            mode="graph",
            dataset="gossipcop",
            graph_id=0
        )

        predict(
            mode="fusion",
            dataset="politifact",
            graph_id=0
        )
        """

        mode = mode.lower().strip()

        if mode == "text":
            return self.predict_text(
                text=kwargs.get("text"),
                model_name=kwargs.get("model_name", "distilbert"),
            )

        elif mode == "graph":
            return self.predict_graph(
                dataset=kwargs.get("dataset", ""),
                graph_id=kwargs.get("graph_id"),
            )

        elif mode == "fusion":
            return self.predict_fusion(
                dataset=kwargs.get("dataset", ""),
                graph_id=kwargs.get("graph_id"),
            )

        else:
            raise ValueError(
                "Invalid inference mode. "
                "Choose from: text, graph, fusion."
            )
