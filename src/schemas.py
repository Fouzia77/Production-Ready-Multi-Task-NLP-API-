from pydantic import BaseModel


class SentimentRequest(BaseModel):
    text: str


class NERRequest(BaseModel):
    text: str


class QARequest(BaseModel):
    context: str
    question: str