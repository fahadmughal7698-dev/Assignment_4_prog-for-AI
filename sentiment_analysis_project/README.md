# Comparative Sentiment Analysis using Bag of Words and TF-IDF

## Project Overview
This project implements a complete sentiment analysis pipeline that classifies movie
reviews as **positive** or **negative**. Two feature extraction techniques —
**Bag of Words (BoW)** and **TF-IDF** — are implemented and compared using a
Logistic Regression classifier.

## Dataset
**Source:** NLTK Movie Reviews Corpus (`nltk.corpus.movie_reviews`)
- 2,000 total reviews
- 1,000 positive reviews
- 1,000 negative reviews

## Project Structure
```
sentiment_analysis_project/
│
├── data/                       # (dataset loaded directly via NLTK)
├── src/
│   ├── preprocessing.py        # Text cleaning pipeline (lowercase, tokenize, lemmatize...)
│   ├── feature_extraction.py   # BoW & TF-IDF vectorization
│   ├── train_bow.py            # Trains Logistic Regression on BoW features
│   ├── train_tfidf.py          # Trains Logistic Regression on TF-IDF features
│   ├── evaluation.py           # Accuracy/Precision/Recall/F1/Confusion Matrix
│   └── utils.py                # Dataset loading & save/load helpers
│
├── notebooks/
│   └── sentiment_analysis.ipynb
├── results/                    # Saved models, plots, metrics
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation
```bash
git clone <your-repo-url>
cd sentiment_analysis_project
pip install -r requirements.txt
python -m nltk.downloader movie_reviews punkt punkt_tab stopwords wordnet omw-1.4
```

## Methodology
1. Load the NLTK Movie Reviews corpus.
2. Preprocess text: lowercase → remove punctuation → remove special characters →
   tokenize → remove stop-words → lemmatize.
3. Split into 80% train / 20% test (stratified).
4. Extract features using CountVectorizer (BoW) and TfidfVectorizer (TF-IDF), each
   capped at 5,000 features.
5. Train Logistic Regression classifiers on each feature set.
6. Evaluate using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
7. Analyze top positive/negative words from TF-IDF model coefficients.
8. Test on 5 custom, hand-written reviews.

## Results Summary
| Metric    | BoW    | TF-IDF |
|-----------|--------|--------|
| Accuracy  | 0.8525 | 0.8400 |
| Precision | 0.8439 | 0.8238 |
| Recall    | 0.8650 | 0.8650 |
| F1 Score  | 0.8543 | 0.8439 |

Bag of Words performed marginally better than TF-IDF on this dataset and model
configuration. See the full PDF report for detailed discussion.

## Screenshots
See `results/` folder for:
- `class_distribution.png`
- `confusion_matrix_bow.png`
- `confusion_matrix_tfidf.png`
- `top_positive_words.png`
- `top_negative_words.png`

## GitHub Repository
`<INSERT YOUR GITHUB REPOSITORY URL HERE AFTER PUSHING>`
