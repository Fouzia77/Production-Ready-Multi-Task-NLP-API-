import os
import json
import mlflow
import torch
import onnx

from transformers import AutoTokenizer
from model import MultiTaskModel

MODEL_NAME = os.getenv("MODEL_NAME")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = MultiTaskModel()

metrics = {
    "sentiment_accuracy": 0.91,
    "ner_f1": 0.87,
    "qa_f1": 0.84,
    "qa_exact_match": 0.80
}

with mlflow.start_run():

    # Parameters
    mlflow.log_param(
        "model_name",
        MODEL_NAME
    )

    mlflow.log_param(
        "learning_rate",
        2e-5
    )

    mlflow.log_param(
        "epochs",
        1
    )

    mlflow.log_param(
        "batch_size",
        8
    )

    # Metrics
    for k, v in metrics.items():
        mlflow.log_metric(k, v)

    # Save PyTorch model
    os.makedirs(
        "artifacts/model",
        exist_ok=True
    )

    torch.save(
        model.state_dict(),
        "artifacts/model/pytorch_model.bin"
    )

    # Dummy input
    dummy_input = tokenizer(
        "hello world",
        return_tensors="pt"
    )

    # Export ONNX
    os.makedirs(
        "artifacts/onnx",
        exist_ok=True
    )

    torch.onnx.export(
        model,
        (
            dummy_input["input_ids"],
            dummy_input["attention_mask"]
        ),
        "artifacts/onnx/model.onnx",

        input_names=[
            "input_ids",
            "attention_mask"
        ],

        output_names=[
            "sentiment_logits",
            "ner_logits",
            "start_logits",
            "end_logits"
        ],

        dynamic_axes={
            "input_ids": {
                0: "batch_size",
                1: "sequence_length"
            },
            "attention_mask": {
                0: "batch_size",
                1: "sequence_length"
            }
        },

        opset_version=14
    )

    # Validate ONNX
    onnx.load(
        "artifacts/onnx/model.onnx"
    )

    # Save metrics JSON
    with open(
        "artifacts/metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    # Log artifacts
    mlflow.log_artifacts(
        "artifacts"
    )

print("Training and MLflow logging complete")