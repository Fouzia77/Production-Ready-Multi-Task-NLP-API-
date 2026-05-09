import os
import mlflow
import onnxruntime as ort

from fastapi import FastAPI
from transformers import pipeline

from prometheus_fastapi_instrumentator import (
    Instrumentator
)

from src.schemas import (
    SentimentRequest,
    NERRequest,
    QARequest
)

app = FastAPI()

# Prometheus metrics
Instrumentator().instrument(app).expose(app)

MODEL_NAME = os.getenv("MODEL_NAME")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI"
)

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME"
)

# Connect MLflow
mlflow.set_tracking_uri(
    MLFLOW_TRACKING_URI
)

client = mlflow.tracking.MlflowClient()

experiment = client.get_experiment_by_name(
    EXPERIMENT_NAME
)

runs = client.search_runs(
    experiment.experiment_id,
    order_by=[
        "attributes.start_time DESC"
    ],
    max_results=1
)

run_id = runs[0].info.run_id

# Download ONNX artifact
local_path = client.download_artifacts(
    run_id,
    "onnx/model.onnx"
)

# Load ONNX model
session = ort.InferenceSession(
    local_path
)

# NLP pipelines
sentiment_pipeline = pipeline(
    "sentiment-analysis"
)

ner_pipeline = pipeline(
    "ner",
    grouped_entities=True
)

qa_pipeline = pipeline(
    "question-answering"
)

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


@app.post("/predict/sentiment")
def predict_sentiment(
    data: SentimentRequest
):

    result = sentiment_pipeline(
        data.text
    )[0]

    return {
        "text": data.text,
        "sentiment": result[
            "label"
        ].lower(),
        "score": float(
            result["score"]
        )
    }


@app.post("/predict/ner")
def predict_ner(
    data: NERRequest
):

    result = ner_pipeline(
        data.text
    )

    entities = []

    for r in result:

        entities.append({
            "text": r["word"],
            "type": r[
                "entity_group"
            ],
            "start_char": r[
                "start"
            ],
            "end_char": r[
                "end"
            ]
        })

    return {
        "text": data.text,
        "entities": entities
    }


@app.post("/predict/qa")
def predict_qa(
    data: QARequest
):

    result = qa_pipeline({
        "context": data.context,
        "question": data.question
    })

    return {
        "context": data.context,
        "question": data.question,
        "answer": {
            "text": result[
                "answer"
            ],
            "start_char": result[
                "start"
            ],
            "end_char": result[
                "end"
            ],
            "score": float(
                result["score"]
            )
        }
    }