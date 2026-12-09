Streamlit web app for predictions
What it does: classifies news text as real or fake
Live demo: your Streamlit link
Dataset: the Kaggle link (Fake and Real News Dataset by Clément Bisaillon)
Method: cleaning, TF-IDF, Logistic Regression
Results: about 98% accuracy, with precision and recall of 0.98-0.99
Data leakage you found: (1) 99% of real articles had a "Reuters" tag, and (2) the subject column separated real from fake perfectly. You removed both.
Limitations: the model learns the writing style and topics of this dataset's sources, not truth. It misses formal-sounding fake news and flags tabloid-style real news.
