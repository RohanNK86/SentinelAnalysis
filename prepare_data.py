import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from sentiment import DATASET, LABELS, ROOT, SEED, clean_review, write_json


CLASS_TARGETS = (12_000, 6_000, 32_000)
SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
RATING_LABELS = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
KEY_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
MISSING = {"nan", "none", "null", "n a", "na", "no comment", "no comments", "no review"}


@dataclass(frozen=True)
class Review:
    source_row: int
    product_name: str
    product_key: str
    rating: int
    text: str
    quality: tuple

    @property
    def label(self):
        return RATING_LABELS[self.rating]


def normalized_key(text):
    return " ".join(KEY_WORDS.findall(text.casefold()))


def select_reviews(source):
    rng = random.Random(SEED)
    counts = Counter()
    unique = {}
    conflicting = set()
    with source.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as file:
        reader = csv.DictReader(file)
        if not {"ProductName", "Rate", "Summary"}.issubset(reader.fieldnames or []):
            raise ValueError("Source CSV must contain ProductName, Rate and Summary.")
        for source_row, row in enumerate(reader, start=1):
            counts["source_rows"] += 1
            rating = (row["Rate"] or "").strip()
            if None in row or rating not in {"1", "2", "3", "4", "5"}:
                counts["invalid_rows"] += 1
                continue
            product = clean_review(row["ProductName"] or "")
            text = clean_review(row["Summary"] or "")
            key = normalized_key(text)
            product_key = normalized_key(product)
            words = WORDS.findall(text.casefold())
            distinct_words = len(set(words) - {"http", "user"})
            if not product_key or key in MISSING or distinct_words < 4 or sum(map(len, words)) < 15:
                counts["low_information_rows"] += 1
                continue
            quality = (min(distinct_words, 24), min(len(words), 36), rng.random())
            review = Review(source_row, product, product_key, int(rating), text, quality)
            other = unique.get(key)
            if other is None:
                unique[key] = review
                continue
            counts["duplicate_rows"] += 1
            if other.label != review.label:
                conflicting.add(key)
            elif review.quality > other.quality:
                unique[key] = review

    counts["conflicting_duplicate_keys"] = len(conflicting)
    candidates = defaultdict(list)
    for key, review in unique.items():
        if key not in conflicting:
            candidates[review.label].append(review)

    selected = []
    for label, target in enumerate(CLASS_TARGETS):
        rows = candidates[label]
        counts[f"eligible_{LABELS[label].lower()}"] = len(rows)
        if len(rows) < target:
            raise ValueError(f"Only {len(rows):,} unique {LABELS[label]} rows passed filtering. Target is {target:,}.")
        selected.extend(sorted(rows, key=lambda review: review.quality, reverse=True)[:target])
    return selected, counts


def assign_products(reviews):
    product_counts = defaultdict(lambda: [0] * len(LABELS))
    for review in reviews:
        product_counts[review.product_key][review.label] += 1

    products = sorted(product_counts)
    rng = random.Random(SEED)
    holdout_products = round(len(products) * SPLIT_FRACTIONS["test"])
    if not holdout_products or 2 * holdout_products >= len(products):
        raise ValueError("There are too few products for three disjoint splits.")

    best_score = float("inf")
    for _ in range(1_000):
        rng.shuffle(products)
        validation = products[:holdout_products]
        test = products[holdout_products:2 * holdout_products]
        counts = [
            [sum(product_counts[product][label] for product in group) for label in range(len(LABELS))]
            for group in (validation, test)
        ]
        score = sum(
            (observed / target - SPLIT_FRACTIONS["test"]) ** 2
            for group_counts in counts for observed, target in zip(group_counts, CLASS_TARGETS)
        )
        if score < best_score:
            best_score = score
            holdouts = {product: "validation" for product in validation}
            holdouts.update(dict.fromkeys(test, "test"))
    return {product: holdouts.get(product, "train") for product in products}


def prepare_dataset(source=ROOT / "flipkart_product.csv", output=DATASET):
    source, output = Path(source), Path(output)
    reviews, counts = select_reviews(source)
    by_product = assign_products(reviews)
    splits = {split: Counter({label: 0 for label in LABELS}) for split in SPLIT_FRACTIONS}
    products = defaultdict(set)
    ratings = Counter()
    split_order = {split: index for index, split in enumerate(splits)}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_row", "split", "label", "sentiment", "rating", "product_name", "review_text"])
        for review in sorted(reviews, key=lambda row: (split_order[by_product[row.product_key]], row.source_row)):
            split = by_product[review.product_key]
            sentiment = LABELS[review.label]
            writer.writerow([review.source_row, split, review.label, sentiment, review.rating, review.product_name, review.text])
            splits[split][sentiment] += 1
            products[split].add(review.product_key)
            ratings[review.rating] += 1
    temporary.replace(output)

    manifest = {
        "source": source.name,
        "rows": len(reviews),
        "seed": SEED,
        "filtering": counts,
        "ratings": dict(sorted(ratings.items())),
        "splits": {
            split: {"rows": sum(labels.values()), "products": len(products[split]), "labels": labels}
            for split, labels in splits.items()
        },
    }
    write_json(output.with_suffix(".json"), manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate 50,000 Flipkart product reviews.")
    parser.add_argument("--source", type=Path, default=ROOT / "flipkart_product.csv")
    parser.add_argument("--output", type=Path, default=DATASET)
    arguments = parser.parse_args()
    manifest = prepare_dataset(arguments.source, arguments.output)
    for split, summary in manifest["splits"].items():
        print(f"{split}: {summary['rows']:,} reviews across {summary['products']} products. {dict(summary['labels'])}")
