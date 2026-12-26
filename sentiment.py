import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "flipkart_product_50k.csv"
ARTIFACTS = ROOT / "artifacts"
LABELS = ("Negative", "Neutral", "Positive")
BASE_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
BASE_REVISION = "3216a57"
MAX_LENGTH = 128
SEED = 42


def clean_review(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("?\udcff?\udcff", " ").replace("\u00c2 ", " ")
    text = re.sub(r"[\udc80-\udcff\x80-\x9f\ufffd]+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?:https?://|www\.)\S+", "http", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\S)@\w+", "@user", text)
    return " ".join(text.split())


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_roberta(source=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if source is None:
        cached = ROOT / ".venv" / "cardiff-roberta"
        source = cached if (cached / "pytorch_model.bin").is_file() else BASE_MODEL
    options = {"revision": BASE_REVISION} if source == BASE_MODEL else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(source, **options)
    labels = tuple(model.config.id2label[index].casefold() for index in range(model.config.num_labels))
    if labels != tuple(label.casefold() for label in LABELS):
        raise ValueError(f"Unexpected checkpoint label order: {labels}")
    return tokenizer, model


def predict_review(text, tokenizer, model):
    import torch

    text = clean_review(text)
    if not text:
        raise ValueError("Enter a review with text.")
    max_length = getattr(model.config, "review_max_length", MAX_LENGTH)
    inputs = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        scores = model(**inputs).logits[0].float().softmax(dim=-1).tolist()
    return dict(zip(LABELS, scores))
