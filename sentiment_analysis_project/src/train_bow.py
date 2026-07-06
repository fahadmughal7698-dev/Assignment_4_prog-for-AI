"""
train_bow.py
------------
Purpose: Trains a Logistic Regression sentiment classifier using
Bag-of-Words features and saves the trained model + vectorizer.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from preprocessing import preprocess_text
from feature_extraction import build_bow_features
from utils import load_movie_reviews_dataset, save_object, ensure_dir


def train_bow_model():
    df = load_movie_reviews_dataset()
    df['clean_review'] = df['review'].apply(preprocess_text)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df['clean_review'], df['sentiment'], test_size=0.2,
        random_state=42, stratify=df['sentiment'])

    vectorizer, X_train, X_test = build_bow_features(X_train_text, X_test_text)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    ensure_dir('../results')
    save_object(model, '../results/bow_logistic_model.pkl')
    save_object(vectorizer, '../results/bow_vectorizer.pkl')

    return model, vectorizer, X_test, y_test, X_test_text


if __name__ == "__main__":
    train_bow_model()
    print("Bag-of-Words model trained and saved.")
