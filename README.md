Sentiment Analysis — Bag of Words vs TF-IDF
Project Overview
A complete sentiment analysis system that compares two popular text feature extraction techniques: Bag of Words (BoW) and TF-IDF (Term Frequency–Inverse Document Frequency) using Logistic Regression on the NLTK Movie Reviews corpus.

Dataset
Source: NLTK Movie Reviews Corpus
Total Reviews: 2000
Positive Reviews: 1000
Negative Reviews: 1000
Class Balance: 50% Positive / 50% Negative
Project Structure
sentiment_analysis_project/
├── data/
├── src/
│   ├── preprocessing.py       
│   ├── feature_extraction.py  
│   ├── train_bow.py           
│   ├── train_tfidf.py         
│   ├── evaluation.py          
│   └── utils.py               
├── notebooks/
│   └── sentiment_analysis.ipynb
├── results/
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── metrics_comparison.png
│   └── feature_importance.png
├── requirements.txt
└── .gitignore
Installation
1. Create virtual environment
python -m venv venv
venv\Scripts\activate
2. Install dependencies

pip install -r requirements.txt
3. Download NLTK data

python -c "import nltk; nltk.download('movie_reviews'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"
4. Run the notebook

cd notebooks
jupyter notebook
Methodology
Data Exploration — Load and analyze 2000 movie reviews
Preprocessing — Lowercase, remove punctuation, tokenize, remove stopwords, lemmatize
Feature Extraction — Convert text to numerical vectors using BoW and TF-IDF
Model Training — Train Logistic Regression on both feature sets
Evaluation — Compare models using Accuracy, Precision, Recall, F1-score
Feature Analysis — Identify top positive and negative words
Results Summary
Metric	BoW	TF-IDF
Accuracy	0.8500	0.8575
Precision	0.8500	0.8575
Recall	0.8500	0.8575
F1 Score	0.8500	0.8575
TF-IDF outperforms BoW by downweighting common uninformative words and upweighting rare discriminative ones.

Screenshots
Class Distribution
Class Distribution

Confusion Matrices
Confusion Matrices

Performance Comparison
Metrics Comparison

Feature Importance
Feature Importance

Technologies Used
Python 3.10
NLTK
Scikit-learn
Pandas
NumPy
Matplotlib
Seaborn
Joblib
