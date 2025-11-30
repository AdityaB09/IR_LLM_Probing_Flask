# datasets.py
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import nltk

from kaggle_utils import download_kaggle_dataset

TaskData = Tuple[List[str], List[int]]


# ---------- Sarcasm (Kaggle headlines) ----------

def load_sarcasm_dataset(max_samples: int = 2000) -> TaskData:
    task_dir = download_kaggle_dataset("sarcasm_kaggle")
    # The dataset ships as a JSONL file with "headline" and "is_sarcastic"
    json_files = list(task_dir.rglob("*.json"))
    if not json_files:
        raise RuntimeError("No JSON files found in sarcasm dataset.")
    path = json_files[0]
    records = pd.read_json(path, lines=True)

    texts = records["headline"].astype(str).tolist()
    labels = records["is_sarcastic"].astype(int).tolist()

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- Fake vs Real News ----------

def load_fake_news_dataset(max_samples: int = 2000) -> TaskData:
    task_dir = download_kaggle_dataset("fake_news")
    # Common layout: two CSVs, one real and one fake
    csv_files = list(task_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in fake news dataset.")

    frames = []
    for p in csv_files:
        df = pd.read_csv(p)
        # Try to infer label from filename
        if "fake" in p.stem.lower():
            df["__label__"] = 1
        elif "real" in p.stem.lower():
            df["__label__"] = 0
        elif "label" in df.columns:
            df["__label__"] = df["label"]
        else:
            continue
        frames.append(df)

    if not frames:
        raise RuntimeError("Could not infer labels in fake news dataset.")

    df_all = pd.concat(frames, ignore_index=True)
    text_col = "text" if "text" in df_all.columns else df_all.columns[0]
    texts = df_all[text_col].astype(str).tolist()
    labels = df_all["__label__"].astype(int).tolist()

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- Amazon Reviews (CSV sentiment) ----------

def load_amazon_reviews_dataset(max_samples: int = 2000) -> TaskData:
    """
    Expect a CSV with at least: 'reviewText' or 'Text', and 'overall' or 'label'.
    We map 1–2 stars -> 0 (negative), 4–5 -> 1 (positive). Neutral dropped.
    """
    task_dir = download_kaggle_dataset("amazon_reviews")
    csv_files = list(task_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in amazon reviews dataset.")
    df = pd.read_csv(csv_files[0])

    text_col = None
    for c in ["reviewText", "Text", "review", "body"]:
        if c in df.columns:
            text_col = c
            break
    if text_col is None:
        raise RuntimeError("Could not find a text column in amazon reviews CSV.")

    if "overall" in df.columns:
        stars = df["overall"].astype(float)
        labels = []
        texts = []
        for t, s in zip(df[text_col].astype(str), stars):
            if s <= 2:
                labels.append(0)
                texts.append(t)
            elif s >= 4:
                labels.append(1)
                texts.append(t)
            # drop 3-star
    elif "label" in df.columns:
        labels = df["label"].astype(int).tolist()
        texts = df[text_col].astype(str).tolist()
    else:
        raise RuntimeError("Expected 'overall' or 'label' in amazon reviews CSV.")

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- IMDB 50K sentiment ----------

def load_imdb_reviews_dataset(max_samples: int = 2000) -> TaskData:
    task_dir = download_kaggle_dataset("imdb_reviews")
    csv_path = task_dir / "IMDB Dataset.csv"
    if not csv_path.exists():
        csv_files = list(task_dir.rglob("*.csv"))
        if not csv_files:
            raise RuntimeError("No CSV files found in IMDB dataset.")
        csv_path = csv_files[0]

    df = pd.read_csv(csv_path)
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise RuntimeError("Expected 'review' and 'sentiment' columns in IMDB CSV.")

    texts = df["review"].astype(str).tolist()
    labels = [1 if s.lower() == "positive" else 0 for s in df["sentiment"]]

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- Hate Speech ----------

def load_hate_speech_dataset(max_samples: int = 2000) -> TaskData:
    task_dir = download_kaggle_dataset("hate_speech")
    csv_files = list(task_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in hate-speech dataset.")
    df = pd.read_csv(csv_files[0])

    # Dataset usually has "tweet" and "class" or "label"
    text_col = "tweet" if "tweet" in df.columns else "text"
    label_col = "class" if "class" in df.columns else "label"

    if text_col not in df.columns or label_col not in df.columns:
        raise RuntimeError("Could not find text/label columns in hate-speech CSV.")

    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(int).tolist()

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- POS Structural Task (Treebank) ----------

def load_pos_treebank_dataset(max_samples: int = 2000) -> TaskData:
    """
    Simple POS “bag of tags” structural task using the NLTK treebank.
    Label = most frequent POS tag in the sentence (crude but structural).
    """
    nltk.download("treebank", quiet=True)
    from nltk.corpus import treebank

    sents = treebank.tagged_sents()
    texts: List[str] = []
    labels: List[int] = []

    tag_vocab: List[str] = []
    tag_to_id = {}

    for sent in sents[:max_samples]:
        words = [w for (w, _) in sent]
        tags = [t for (_, t) in sent]
        text = " ".join(words)

        # majority POS tag
        tag_counts = {}
        for t in tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1
        majority_tag = max(tag_counts.items(), key=lambda x: x[1])[0]

        if majority_tag not in tag_to_id:
            tag_to_id[majority_tag] = len(tag_vocab)
            tag_vocab.append(majority_tag)

        texts.append(text)
        labels.append(tag_to_id[majority_tag])

    return texts, labels


# ---------- NEW: AG News topic classification ----------

def load_ag_news_dataset(max_samples: int = 2000) -> TaskData:
    """
    4-way topic classification (World, Sports, Business, Sci/Tech).
    """
    task_dir = download_kaggle_dataset("ag_news")
    csv_files = list(task_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in AG News dataset.")
    df = pd.read_csv(csv_files[0])

    # Common schemas: 'Class Index', 'Description' or 'Title', 'Description'
    label_col = None
    for c in ["ClassIndex", "class_index", "label", "Class Index"]:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise RuntimeError("Could not find label column in AG News CSV.")

    text_col = None
    for c in ["Description", "Text", "text", "content"]:
        if c in df.columns:
            text_col = c
            break
    if text_col is None:
        # fallback: concatenate first two text-like columns
        candidates = [c for c in df.columns if df[c].dtype == object]
        if len(candidates) >= 2:
            text_col = candidates[0]
            df[text_col] = df[candidates[0]].astype(str) + " " + df[candidates[1]].astype(str)
        elif candidates:
            text_col = candidates[0]
        else:
            raise RuntimeError("Could not infer text column in AG News CSV.")

    texts = df[text_col].astype(str).tolist()
    # ensure 0..3 labels
    raw_labels = df[label_col]
    if raw_labels.min() == 1:
        labels = (raw_labels.astype(int) - 1).tolist()
    else:
        labels = raw_labels.astype(int).tolist()

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- NEW: SMS Spam / Ham ----------

def load_sms_spam_dataset(max_samples: int = 2000) -> TaskData:
    """
    SMS Spam Collection dataset. Usually: 'v1' = label, 'v2' = text
    """
    task_dir = download_kaggle_dataset("sms_spam")
    csv_files = list(task_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in SMS spam dataset.")
    df = pd.read_csv(csv_files[0], encoding="latin-1")

    text_col = None
    for c in ["v2", "message", "text"]:
        if c in df.columns:
            text_col = c
            break
    if text_col is None:
        raise RuntimeError("Could not find text column in SMS spam CSV.")

    label_col = None
    for c in ["v1", "label", "class"]:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise RuntimeError("Could not find label column in SMS spam CSV.")

    texts = df[text_col].astype(str).tolist()
    labels = [1 if str(l).lower().startswith("spam") else 0 for l in df[label_col]]

    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]
        labels = labels[:max_samples]
    return texts, labels


# ---------- Registry ----------

TASK_LOADERS = {
    "sarcasm_kaggle": load_sarcasm_dataset,
    "fake_news": load_fake_news_dataset,
    "amazon_reviews": load_amazon_reviews_dataset,
    "imdb_reviews": load_imdb_reviews_dataset,
    "hate_speech": load_hate_speech_dataset,
    "pos_treebank": load_pos_treebank_dataset,
    "ag_news": load_ag_news_dataset,      # NEW
    "sms_spam": load_sms_spam_dataset,    # NEW
}
