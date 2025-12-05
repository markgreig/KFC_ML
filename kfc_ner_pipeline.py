"""Utilities for training and applying a competitor NER classifier on KFC data.

The notebook versions in this repository already contain full pipelines, but this
module packages the critical logic into reusable functions so you can:

1. Train a text classifier that predicts the primary competitor mentioned
   in a tweet or social post.
2. Apply the trained model to new CSV files and attach the predicted
   competitor label to each row.

Example (training):
    from kfc_ner_pipeline import (
        NERConfig,
        load_dataset,
        split_dataset,
        build_trainer,
        compute_metrics,
    )

    config = NERConfig()
    df = load_dataset("KFC_social_data.xlsx - Sheet1.csv", config)
    train_df, eval_df = split_dataset(df, test_size=0.15, seed=config.seed, label_column=config.label_column)
    trainer, label2id = build_trainer(train_df, eval_df, config)
    trainer.train()
    trainer.save_model(config.output_dir)

Example (inference):
    from kfc_ner_pipeline import load_inference_assets, predict_competitor

    model, tokenizer, id2label = load_inference_assets(config.output_dir)
    prediction = predict_competitor(
        "Burger King is improving its cows' diet...", model, tokenizer, id2label, config
    )
    print(prediction)

The defaults target the structure of the `KFC_social_data.xlsx - Sheet1.csv`
file shipped with this repository: `Full Text` contains the text to classify
and `Competitor` is the label column. Adjust `NERConfig.text_column` or
`NERConfig.label_column` if your data uses different names.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


@dataclass
class NERConfig:
    """Configuration for training and inference."""

    model_name: str = "distilbert-base-uncased"
    text_column: str = "Full Text"
    label_column: str = "Competitor"
    max_length: int = 192
    learning_rate: float = 5e-5
    num_train_epochs: int = 4
    train_batch_size: int = 16
    eval_batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    seed: int = 42
    output_dir: str = "./kfc_ner_model"
    logging_steps: int = 50
    evaluation_strategy: str = "epoch"
    save_strategy: str = "epoch"


class TweetNERDataset(Dataset):
    """Simple torch Dataset for competitor NER."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""

    if not isinstance(text, str):
        return ""
    return " ".join(text.replace("\n", " ").split())


def load_dataset(path: str, config: NERConfig) -> pd.DataFrame:
    """Load the CSV dataset and keep only relevant columns.

    Rows with missing text or labels are dropped, and text is lightly
    normalized to remove excess whitespace.
    """

    df = pd.read_csv(path)
    if config.text_column not in df.columns or config.label_column not in df.columns:
        raise ValueError(
            f"Dataset must contain '{config.text_column}' and '{config.label_column}' columns."
        )

    df = df[[config.text_column, config.label_column]].dropna()
    df[config.text_column] = df[config.text_column].apply(clean_text)
    df = df[df[config.text_column].str.len() > 0]
    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
    label_column: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train/validation split while preserving class balance.

    The label column defaults to the second column if not provided so the
    function can be used with minimal arguments, but supplying it explicitly
    avoids surprises when the dataframe ordering changes.
    """

    label_series = df[label_column] if label_column else df[df.columns[1]]
    train_df, eval_df = train_test_split(
        df,
        test_size=test_size,
        stratify=label_series,
        random_state=seed,
    )
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def encode_labels(labels: Iterable[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create label mappings sorted alphabetically for stability."""

    label_list = sorted({label for label in labels})
    label2id = {label: idx for idx, label in enumerate(label_list)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def compute_metrics(eval_pred):
    """Compute weighted precision/recall/F1 and accuracy for Trainer."""

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    accuracy = (preds == labels).mean()
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def build_trainer(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    config: NERConfig,
) -> Tuple[Trainer, Dict[str, int]]:
    """Create a Hugging Face Trainer for competitor NER."""

    label2id, id2label = encode_labels(train_df[config.label_column])
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    train_dataset = TweetNERDataset(
        train_df[config.text_column].tolist(),
        [label2id[label] for label in train_df[config.label_column]],
        tokenizer,
        config.max_length,
    )
    eval_dataset = TweetNERDataset(
        eval_df[config.text_column].tolist(),
        [label2id[label] for label in eval_df[config.label_column]],
        tokenizer,
        config.max_length,
    )

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        evaluation_strategy=config.evaluation_strategy,
        save_strategy=config.save_strategy,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=config.logging_steps,
        seed=config.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    return trainer, label2id


def train_and_save(
    train_csv: str,
    config: NERConfig,
    test_size: float = 0.15,
) -> Trainer:
    """Run the full training loop and save the model to ``config.output_dir``."""

    df = load_dataset(train_csv, config)
    train_df, eval_df = split_dataset(
        df, test_size=test_size, seed=config.seed, label_column=config.label_column
    )
    trainer, _ = build_trainer(train_df, eval_df, config)
    trainer.train()
    trainer.save_model(config.output_dir)
    return trainer


def load_inference_assets(output_dir: str):
    """Load model, tokenizer, and id2label mapping from a saved checkpoint."""

    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    id2label = model.config.id2label
    return model, tokenizer, id2label


def predict_competitor(
    text: str,
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    id2label: Dict[int, str],
    config: NERConfig,
) -> Dict[str, float | str]:
    """Run a single-text prediction and return label + confidence."""

    cleaned = clean_text(text)
    inputs = tokenizer(
        cleaned,
        truncation=True,
        padding="max_length",
        max_length=config.max_length,
        return_tensors="pt",
    )
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        scores = torch.softmax(outputs.logits, dim=-1).squeeze(0)
    prob, label_idx = torch.max(scores, dim=-1)
    return {
        "text": cleaned,
        "label": id2label[int(label_idx)],
        "confidence": float(prob),
    }


def batch_predict(
    texts: Sequence[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    id2label: Dict[int, str],
    config: NERConfig,
) -> List[Dict[str, float | str]]:
    """Predict competitor labels for a list of texts."""

    return [predict_competitor(text, model, tokenizer, id2label, config) for text in texts]


def attach_predictions(
    input_csv: str,
    output_csv: str,
    model_dir: str,
    config: NERConfig,
) -> pd.DataFrame:
    """Apply the trained model to a CSV and store predictions as new columns."""

    df = pd.read_csv(input_csv)
    model, tokenizer, id2label = load_inference_assets(model_dir)
    predictions = batch_predict(df[config.text_column].fillna("").tolist(), model, tokenizer, id2label, config)
    df["predicted_competitor"] = [pred["label"] for pred in predictions]
    df["prediction_confidence"] = [pred["confidence"] for pred in predictions]
    df.to_csv(output_csv, index=False)
    return df


def _build_arg_parser() -> argparse.ArgumentParser:
    """CLI for simple training and batch prediction workflows."""

    parser = argparse.ArgumentParser(
        description="Train and apply the KFC competitor NER classifier without notebooks."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model and save a checkpoint")
    train_parser.add_argument("--train-csv", required=True, help="Path to the labeled CSV file")
    train_parser.add_argument(
        "--output-dir",
        default=NERConfig.output_dir,
        help="Where to save the trained model (default: ./kfc_ner_model)",
    )
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Proportion of data used for evaluation (default: 0.15)",
    )

    predict_parser = subparsers.add_parser(
        "predict", help="Attach model predictions to a CSV file"
    )
    predict_parser.add_argument("--input-csv", required=True, help="CSV to run inference on")
    predict_parser.add_argument(
        "--output-csv",
        required=True,
        help="Destination CSV with prediction columns added",
    )
    predict_parser.add_argument(
        "--model-dir",
        default=NERConfig.output_dir,
        help="Directory containing a saved checkpoint (default: ./kfc_ner_model)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for CLI use cases."""

    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    config = NERConfig()

    if args.command == "train":
        config.output_dir = args.output_dir
        train_and_save(args.train_csv, config, test_size=args.test_size)
    elif args.command == "predict":
        attach_predictions(
            args.input_csv,
            args.output_csv,
            args.model_dir,
            config,
        )
    else:
        parser.error("Unknown command")


__all__ = [
    "NERConfig",
    "TweetNERDataset",
    "clean_text",
    "load_dataset",
    "split_dataset",
    "encode_labels",
    "compute_metrics",
    "build_trainer",
    "train_and_save",
    "load_inference_assets",
    "predict_competitor",
    "batch_predict",
    "attach_predictions",
    "main",
]


if __name__ == "__main__":
    main()
