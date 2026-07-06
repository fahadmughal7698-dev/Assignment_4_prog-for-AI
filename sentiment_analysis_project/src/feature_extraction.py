"""
feature_extraction.py
----------------------
Purpose: Converts cleaned text reviews into numerical feature vectors
using two techniques - Bag of Words (CountVectorizer) and TF-IDF
(TfidfVectorizer) from Scikit-Learn.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def build_bow_features(train_texts, test_texts, max_features=5000):
    """Fit a CountVectorizer (Bag of Words) on the training texts and
    transform both train and test sets. Returns the vectorizer plus
    the resulting sparse feature matrices."""
    vectorizer = CountVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test


def build_tfidf_features(train_texts, test_texts, max_features=5000):
    """Fit a TfidfVectorizer on the training texts and transform both
    train and test sets. Returns the vectorizer plus the resulting
    sparse feature matrices."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test
