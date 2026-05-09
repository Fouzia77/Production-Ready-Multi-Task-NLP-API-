import os
import json
from datasets import load_dataset

os.makedirs(
    "data/processed",
    exist_ok=True
)

LIMIT = 2000

# ---------------- SENTIMENT ---------------- #

sst2 = load_dataset(
    "glue",
    "sst2"
)

for split in [
    "train",
    "validation"
]:

    dataset = sst2[split]

    limit = min(
        LIMIT,
        len(dataset)
    )

    data = []

    for item in dataset.select(
        range(limit)
    ):

        data.append({
            "text": item["sentence"],
            "label": int(
                item["label"]
            )
        })

    with open(
        f"data/processed/sentiment_{split}.json",
        "w"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )

# ---------------- NER ---------------- #

conll = load_dataset(
    "conll2003",
    trust_remote_code=True
)

for split in [
    "train",
    "validation"
]:

    dataset = conll[split]

    limit = min(
        LIMIT,
        len(dataset)
    )

    data = []

    for item in dataset.select(
        range(limit)
    ):

        data.append({
            "tokens": item["tokens"],
            "tags": item["ner_tags"]
        })

    with open(
        f"data/processed/ner_{split}.json",
        "w"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )

# ---------------- QA ---------------- #

squad = load_dataset(
    "squad"
)

for split in [
    "train",
    "validation"
]:

    dataset = squad[split]

    limit = min(
        LIMIT,
        len(dataset)
    )

    data = []

    for item in dataset.select(
        range(limit)
    ):

        data.append({
            "context": item["context"],
            "question": item["question"],
            "answers": item["answers"]
        })

    with open(
        f"data/processed/qa_{split}.json",
        "w"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )

print("Preprocessing complete")