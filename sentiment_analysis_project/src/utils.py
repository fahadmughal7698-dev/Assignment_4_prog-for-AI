"""
utils.py
--------
Purpose: Shared helper functions used across the project - loading the
NLTK Movie Reviews dataset into a pandas DataFrame, saving/loading
objects with joblib, and generic small utilities reused by multiple
scripts (train_bow.py, train_tfidf.py, evaluation.py).
"""

import os
import joblib
import pandas as pd
import nltk
from nltk.corpus import movie_reviews

nltk.download('movie_reviews', quiet=True)


def load_movie_reviews_dataset() -> pd.DataFrame:
    """Load the NLTK Movie Reviews corpus (2000 reviews: 1000 positive,
    1000 negative) into a pandas DataFrame with columns
    ['review', 'sentiment'] where sentiment is 'pos' or 'neg'."""
    data = []
    for category in movie_reviews.categories():          # ['neg', 'pos']
        for fileid in movie_reviews.fileids(category):
            text = movie_reviews.raw(fileid)
            data.append({'review': text, 'sentiment': category})
    return pd.DataFrame(data)


def save_object(obj, path: str):
    """Save any Python object (model, vectorizer, etc.) to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_object(path: str):
    """Load a previously saved Python object from disk."""
    return joblib.load(path)


def ensure_dir(path: str):
    """Create a directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)
