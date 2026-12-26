import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from sentiment import ARTIFACTS, BASE_MODEL, BASE_REVISION, DATASET, LABELS, MAX_LENGTH, SEED, load_roberta, write_json


class ReviewDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length, sort_by_length=False):
        self.tokens = tokenizer([row["review_text"] for row in rows], truncation=True, max_length=max_length)
        self.labels = [int(row["label"]) for row in rows]
        self.indices = list(range(len(rows)))
        if sort_by_length:
            self.indices.sort(key=lambda index: len(self.tokens["input_ids"][index]))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        item = {key: values[index] for key, values in self.tokens.items()}
        item["labels"] = self.labels[index]
        return item


def read_splits(dataset):
    splits = {name: [] for name in ("train", "validation", "test")}
    with dataset.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            splits[row["split"]].append(row)
    if any(not rows for rows in splits.values()):
        raise ValueError("The curated CSV must contain train, validation and test reviews.")
    return splits


def classification_metrics(actual, predicted):
    label_ids = list(range(len(LABELS)))
    matrix = confusion_matrix(actual, predicted, labels=label_ids)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=label_ids, average=None, zero_division=0,
    )
    classes = {}
    for index, label in enumerate(LABELS):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum()) - tp
        fn = int(matrix[index].sum()) - tp
        tn = len(actual) - tp - fp - fn
        classes[label] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
        }
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "balanced_accuracy": float(recall.mean()),
        "rows": len(actual),
        "per_class": classes,
        "confusion_matrix": matrix.tolist(),
    }


def validation_metrics(evaluation):
    scores = classification_metrics(evaluation.label_ids, evaluation.predictions.argmax(axis=-1))
    return {key: scores[key] for key in ("accuracy", "macro_f1", "weighted_f1")}


def benchmark(model, dataset, collator, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collator)
    actual, predicted = [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for batch in loader:
            actual.extend(batch.pop("labels").tolist())
            logits = model(**batch.to(device)).logits
            predicted.extend(logits.argmax(dim=-1).tolist())
    return actual, predicted


def run_experiment(
    *, dataset=DATASET, output=None, baseline=False, initial_model=None,
    epochs=1, batch_size=16, eval_batch_size=32, gradient_accumulation=2,
    trainable_layers=2, max_length=MAX_LENGTH, max_train_rows=None,
):
    if min(epochs, batch_size, eval_batch_size, gradient_accumulation, max_length) < 1 or trainable_layers < 0:
        raise ValueError("Epochs, batch sizes and sequence length must be positive. Layers must be nonnegative.")
    if max_length > 512:
        raise ValueError("RoBERTa can use at most 512 tokens per review.")
    if baseline and initial_model is not None:
        raise ValueError("The pretrained baseline uses the original CardiffNLP weights.")
    dataset = Path(dataset)
    output = Path(output) if output else ARTIFACTS / ("baseline" if baseline else "roberta")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory for this run.")

    set_seed(SEED)
    splits = read_splits(dataset)
    tokenizer, model = load_roberta(initial_model)
    num_layers = len(model.roberta.encoder.layer)
    if trainable_layers > num_layers:
        raise ValueError(f"RoBERTa has {num_layers} encoder layers.")
    model.config.review_max_length = max_length
    on_cuda = torch.cuda.is_available()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if on_cuda else None)
    test_set = ReviewDataset(splits["test"], tokenizer, max_length, sort_by_length=True)
    majority_id = Counter(int(row["label"]) for row in splits["train"]).most_common(1)[0][0]
    training_rows = splits["train"]
    if max_train_rows is not None:
        from sklearn.model_selection import train_test_split

        training_rows, _ = train_test_split(
            training_rows, train_size=max_train_rows, random_state=SEED,
            stratify=[row["label"] for row in training_rows],
        )

    with TemporaryDirectory(dir=output.parent, prefix=".training-") as scratch:
        scratch = Path(scratch)
        validation = None
        if not baseline:
            if trainable_layers < num_layers:
                model.roberta.embeddings.requires_grad_(False)
                for layer in model.roberta.encoder.layer[:num_layers - trainable_layers]:
                    layer.requires_grad_(False)

            print(f"Training on {len(training_rows):,} reviews using {'CUDA' if on_cuda else 'CPU'}.", flush=True)
            args = TrainingArguments(
                output_dir=str(scratch / "trainer"),
                learning_rate=2e-5,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=eval_batch_size,
                gradient_accumulation_steps=gradient_accumulation,
                num_train_epochs=epochs,
                eval_strategy="epoch",
                save_strategy="epoch" if epochs > 1 else "no",
                load_best_model_at_end=epochs > 1,
                metric_for_best_model="macro_f1",
                greater_is_better=True,
                save_total_limit=1,
                save_only_model=True,
                group_by_length=True,
                weight_decay=0.01,
                warmup_ratio=0.06,
                fp16=on_cuda,
                dataloader_pin_memory=on_cuda,
                report_to="none",
                logging_steps=50,
                disable_tqdm=True,
                seed=SEED,
            )
            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=ReviewDataset(training_rows, tokenizer, max_length),
                eval_dataset=ReviewDataset(splits["validation"], tokenizer, max_length, sort_by_length=True),
                processing_class=tokenizer,
                data_collator=collator,
                compute_metrics=validation_metrics,
            )
            trainer.train()
            validation = next(log for log in reversed(trainer.state.log_history) if "eval_macro_f1" in log)
            if epochs > 1:
                validation = max(
                    (log for log in trainer.state.log_history if "eval_macro_f1" in log),
                    key=lambda log: log["eval_macro_f1"],
                )
            model = trainer.model

        print(f"Evaluating {len(test_set):,} held-out reviews using {'CUDA' if on_cuda else 'CPU'}.", flush=True)
        actual, predicted = benchmark(model, test_set, collator, eval_batch_size)
        report = {
            "run": output.name,
            "model": BASE_MODEL,
            "base_revision": BASE_REVISION if initial_model is None else None,
            "initial_checkpoint": str(initial_model) if initial_model is not None else None,
            "mode": "pretrained" if baseline else "fine-tuned",
            "dataset": dataset.name,
            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "device": torch.cuda.get_device_name() if on_cuda else "CPU",
            "seed": SEED,
            "max_length": max_length,
            "training_rows": 0 if baseline else len(training_rows),
            "epochs": 0 if baseline else epochs,
            "trainable_encoder_layers": 0 if baseline else trainable_layers,
            "validation": validation,
            "test": classification_metrics(actual, predicted),
            "majority_baseline": {"label": LABELS[majority_id], **classification_metrics(actual, [majority_id] * len(actual))},
        }
        run = scratch / "run"
        run.mkdir()
        if not baseline:
            model.save_pretrained(run / "model")
            tokenizer.save_pretrained(run / "model")
        write_json(run / "metrics.json", report)
        run.rename(output)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark or fine-tune RoBERTa on the curated review dataset.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--initial-model", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--trainable-layers", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--max-train-rows", type=int)
    results = run_experiment(**vars(parser.parse_args()))
    print(f"Test accuracy {results['test']['accuracy']:.2%} | Macro F1 {results['test']['macro_f1']:.2%}")
