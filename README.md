# Multi-Task NLP API with BERT, MLflow, ONNX and FastAPI

## Features

- Sentiment Analysis
- Named Entity Recognition (NER)
- Question Answering (QA)
- MLflow Experiment Tracking
- ONNX Model Export
- FastAPI Deployment
- Dockerized Architecture
- Prometheus Metrics Monitoring

---

## Tech Stack

- Python
- FastAPI
- Hugging Face Transformers
- DistilBERT
- MLflow
- ONNX Runtime
- Docker
- Prometheus

---

## Project Structure

```text
multi-task-nlp/
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── README.md
│
├── data/
├── mlruns/
│
└── src/
    ├── main.py
    ├── train.py
    ├── preprocess.py
    ├── model.py
    └── schemas.py
```

---

## Run Project

```bash
docker-compose up --build
```

---

## API Endpoints

### Health Check

```http
GET /health
```

### Sentiment Analysis

```http
POST /predict/sentiment
```

Request:

```json
{
  "text": "I love this product"
}
```

---

### Named Entity Recognition

```http
POST /predict/ner
```

Request:

```json
{
  "text": "Apple is buying a startup in London"
}
```

---

### Question Answering

```http
POST /predict/qa
```

Request:

```json
{
  "context": "Paris is the capital of France",
  "question": "What is the capital of France?"
}
```

---

## Metrics Endpoint

```http
GET /metrics
```

---

## MLflow UI

Open:

```text
http://localhost:5000
```

---

## FastAPI Docs

Open:

```text
http://localhost:8000/docs
```