# Fake News Detection System

A machine learning project that classifies news text as real or fake, with a Streamlit web app.

**Live demo:** https://fake-news-detection-aubcdxr3mwuyshfluq5w2y.streamlit.app/
![App screenshot](app-screenshot.png)
## Dataset
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle (Clément Bisaillon). About 44,000 articles after cleaning (22,848 fake, 21,210 real).

## Method
1. Removed duplicates and empty articles
2. Combined title and text, then cleaned it (lowercase, removed links and punctuation)
3. Split into 80% training and 20% test data
4. Converted text to numbers with TF-IDF (unigrams and bigrams)
5. Trained and compared classifiers, starting with Logistic Regression

## Data leakage found and fixed
- **Reuters tag:** about 99% of real articles contained "(Reuters)", while only 9 fake articles did. I removed it so the model does not use it as a shortcut.
- **Subject column:** two subjects (`politicsNews`, `worldnews`) were 100% real and the other six were 100% fake. I dropped `subject` and `date`.

## Results (Logistic Regression)
- Accuracy: about 98% on 8,812 unseen test articles
- Precision and recall: 0.98-0.99 for both classes
- Confusion matrix: 4,183 real and 4,475 fake correctly classified. 59 real were flagged as fake, and 95 fake were missed.

## Model comparison

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 98.25% | 0.9831 |
| Naive Bayes | 94.54% | 0.9475 |
| Linear SVM | 99.07% | 0.9910 |

Linear SVM scored highest, but I deployed Logistic Regression because it gives probability scores, which the app shows as a confidence percentage. The accuracy difference is under 1%.

## What the model learned
The strongest "fake" signals were words like `video`, `image`, `featured image`, `getty images` and `watch`. The strongest "real" signals were `said`, `told reporters`, `spokesman` and weekday names. So it mostly learns the **writing style of the sources**, not whether claims are true.

## Limitations
- It flags some real tabloid-style or celebrity stories as fake.
- It misses fake articles written in a formal, wire-news style.
- It may perform much worse on news from other sources.
- **Predictions are estimates, not proof.** It does not check facts.

## Project structure
- `notebooks/`: training notebook
- `app/`: Streamlit app and saved model
- `data/`: dataset information
- `src/`: scripts

## Run locally
```
pip install -r requirements.txt
streamlit run app/app.py
```

