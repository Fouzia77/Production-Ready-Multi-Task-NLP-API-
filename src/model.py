import torch
import torch.nn as nn
from transformers import DistilBertModel


class MultiTaskModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = DistilBertModel.from_pretrained(
            "distilbert-base-uncased"
        )

        hidden = 768

        # Sentiment head
        self.sentiment_head = nn.Linear(hidden, 2)

        # NER head
        self.ner_head = nn.Linear(hidden, 9)

        # QA head
        self.qa_head = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        sequence_output = outputs.last_hidden_state

        pooled_output = sequence_output[:, 0]

        sentiment_logits = self.sentiment_head(
            pooled_output
        )

        ner_logits = self.ner_head(
            sequence_output
        )

        qa_logits = self.qa_head(
            sequence_output
        )

        start_logits = qa_logits[:, :, 0]
        end_logits = qa_logits[:, :, 1]

        return (
            sentiment_logits,
            ner_logits,
            start_logits,
            end_logits
        )