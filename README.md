# Twitter Sentiment Analysis

A three-class sentiment classifier (negative / neutral / positive) trained on ~163k tweets using TF-IDF features and Logistic Regression, with an interactive Streamlit app for live predictions.

## Results

- **84.5% accuracy** on a held-out test set of 32,594 tweets
- **Macro F1: 0.84** — performance is even across all three classes, not propped up by the majority class

Per-class breakdown:

| Sentiment | Precision | Recall | F1-score | Support |
|-----------|-----------|--------|----------|---------|
| Negative  | 0.79      | 0.79   | 0.79     | 7,102   |
| Neutral   | 0.79      | 0.96   | 0.87     | 11,042  |
| Positive  | 0.94      | 0.79   | 0.86     | 14,450  |

![Confusion Matrix](confusion_matrix.png)

## The class imbalance problem

The dataset is imbalanced — Positive tweets make up ~44% of the data, Negative only ~22%. A model trained naively on this tends to neglect the smaller Negative class, inflating overall accuracy while quietly failing on the minority.

Two choices address this:

- **Stratified train/test split** — each class keeps its real proportion in both the training and test sets, so evaluation isn't skewed by an unrepresentative split.
- **`class_weight="balanced"`** in the classifier — the model pays proportionally more attention to under-represented classes during training.

The result is a Negative-class recall of 0.79 (rather than collapsing into the teens) and a macro F1 that sits right next to the weighted F1 — the sign of a model that performs evenly across classes.

## Interpretability

Because the model is linear (TF-IDF + Logistic Regression), the words driving each sentiment can be read directly from the learned weights:

```
Top words for Negative: <hate, poor, bad, fake, worst, stupid, failed, wrong, hard, idiot>
Top words for Neutral:  <urges, times india, says govt, hindustan times, form govt, india fourth, modi used, modi led, 200 reasons, modis announcement
>
Top words for Positive: <best, great, good, proud, win, better, lol, successful, right, new
>
```

This is a deliberate trade-off: a linear model is chosen over a deep network partly because its decisions can be inspected and explained, not just measured.

## Tech stack

- Python, pandas, NumPy
- scikit-learn (TF-IDF vectorizer, Logistic Regression)
- matplotlib (confusion matrix)
- Streamlit (web app)
- joblib (model persistence)

## Setup

```bash
git clone https://github.com/iyadmohamedd/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

Download `Twitter_Data.csv` from the [Twitter and Reddit Sentiment Analysis dataset on Kaggle](https://www.kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset) and place it in the project root. The dataset is excluded from the repo because of its size.

## Usage

Reproduce training and evaluation:

```bash
jupyter notebook sentiment_analysis.ipynb
```

Run the web app (requires `sentiment_model.joblib` and `tfidf_vectorizer.joblib`, produced by the notebook):

```bash
streamlit run app.py
```

Then open `http://localhost:8501`, type any sentence, and the app predicts its sentiment with confidence scores for all three classes.

## Model pipeline

1. **Clean** — drop rows with missing text or labels, cast labels to integers.
2. **Split** — 80/20 stratified train/test split.
3. **Vectorize** — TF-IDF with unigrams and bigrams, top 5,000 features, English stop-words removed. Fitted on training data only; the same fitted vectorizer transforms the test set and any new input, so no information leaks from test into training.
4. **Train** — Logistic Regression with balanced class weights.
5. **Evaluate** — accuracy, per-class precision/recall/F1, confusion matrix.
6. **Persist** — model and vectorizer saved with joblib for the app to load.

## Notes and limitations

The training data is drawn from Indian political tweets, so the model is sharpest on that style of language and may be less reliable on other domains (product reviews, casual conversation, etc.). This is a property of the training data, not the method — retraining on a different corpus would shift the model's strengths accordingly.
