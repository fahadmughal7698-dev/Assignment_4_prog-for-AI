"""
preprocessing.py
----------------
Purpose: Implements the complete NLP text preprocessing pipeline used to
clean raw movie review text before feature extraction. Steps include
lowercasing, punctuation/special character removal, tokenization,
stop-word removal, and lemmatization.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()


def to_lowercase(text: str) -> str:
    """Convert all characters in the text to lowercase so that
    'Good' and 'good' are treated as the same token."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Remove standard punctuation characters (.,!?'\" etc.) which
    carry little semantic weight for bag-of-words style models."""
    return text.translate(str.maketrans('', '', string.punctuation))


def remove_special_characters(text: str) -> str:
    """Remove digits, HTML artifacts, and any non-alphabetic
    special symbols, keeping only letters and whitespace."""
    text = re.sub(r'<.*?>', ' ', text)          # HTML tags
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)    # non-alphabetic chars
    text = re.sub(r'\s+', ' ', text).strip()    # collapse whitespace
    return text


def tokenize(text: str):
    """Split the cleaned text into individual word tokens."""
    return word_tokenize(text)


def remove_stopwords(tokens):
    """Remove common English stop-words (e.g. 'the', 'is', 'and')
    that do not contribute discriminative sentiment information."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lemmatize(tokens):
    """Reduce each token to its dictionary (base) form, e.g.
    'running' -> 'run', 'movies' -> 'movie', to reduce vocabulary
    sparsity and group related word forms together."""
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_text(text: str) -> str:
    """Run the full preprocessing pipeline on a single raw review
    and return the cleaned, space-joined string of lemmas."""
    text = to_lowercase(text)
    text = remove_punctuation(text)
    text = remove_special_characters(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return ' '.join(tokens)


def preprocess_step_by_step(text: str) -> dict:
    """Return the intermediate output of every preprocessing step for
    a single review, used for demonstration purposes in the report."""
    steps = {}
    steps['original'] = text
    steps['lowercase'] = to_lowercase(text)
    steps['no_punctuation'] = remove_punctuation(steps['lowercase'])
    steps['no_special_chars'] = remove_special_characters(steps['no_punctuation'])
    tokens = tokenize(steps['no_special_chars'])
    steps['tokenized'] = tokens
    tokens_ns = remove_stopwords(tokens)
    steps['stopwords_removed'] = tokens_ns
    tokens_lem = lemmatize(tokens_ns)
    steps['lemmatized'] = tokens_lem
    steps['final'] = ' '.join(tokens_lem)
    return steps


if __name__ == "__main__":
    sample = "This movie was ABSOLUTELY fantastic!! I can't believe how amazing the acting was <br/> 10/10 would watch again."
    for k, v in preprocess_step_by_step(sample).items():
        print(f"{k}: {v}\n")
