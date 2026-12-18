# Amazon Product Review Sentiment Analysis (Week 3)

A binary sentiment classifier that labels product reviews as **positive** or **negative**,
built with Python, Pandas, NumPy and Scikit-learn.

## Project structure

```
amazon-review-sentiment/
├── data/reviews.csv            # synthetic demo data (replace with the Amazon dataset)
├── make_sample_data.py         # generates the synthetic demo data
├── models/                     # trained model is saved here
├── sentiment_analysis.py       # full pipeline
├── requirements.txt
└── README.md
```

## Run it

```bash
pip install -r requirements.txt
python sentiment_analysis.py                    # uses data/reviews.csv
python sentiment_analysis.py data/amazon.csv    # use your own dataset
```

## Run it in Google Colab

1. Open https://colab.research.google.com and create a new notebook.
2. Upload `data/reviews.csv` (or your Amazon CSV) using the folder icon on the left.
3. Paste the contents of `sentiment_analysis.py` into a cell and run it.
   Colab already has pandas, numpy and scikit-learn installed.

## Using a real Amazon dataset

Any CSV with a review text column and a numeric star rating works. Popular options are the
"Amazon Product Reviews" datasets on Kaggle. If your column names differ, change `TEXT_COL`
and `RATING_COL` at the top of `sentiment_analysis.py`. For a quick run, 5,000 to 20,000 rows
is plenty.

## How it works

| Step | What happens |
|------|--------------|
| Load & label | Ratings 4-5 become positive, 1-2 become negative, 3 is dropped |
| Clean | Lowercase, remove HTML, URLs, digits and punctuation |
| Features | TF-IDF on unigrams and bigrams (so "not good" keeps its meaning) |
| Split | 80% train / 20% test, stratified by class |
| Model | Logistic Regression with balanced class weights |
| Evaluate | Accuracy, F1-score, confusion matrix, classification report |

Stop words are deliberately not removed, because words like "not" and "no" carry sentiment.

## Metrics

The script prints accuracy, F1-score, the confusion matrix and a classification report.
Accuracy alone can be misleading on imbalanced data, which is why F1-score is also reported.

**Note:** the bundled `data/reviews.csv` is synthetic, built from sentence templates, so it is
too easy and gives close to 100% accuracy. That only proves the pipeline runs. Run the script on
a real Amazon review dataset and report those numbers in your LinkedIn post and README.
Real product reviews usually give a few points lower than this, with more errors on sarcasm
and mixed reviews.

## Author

Rahul Pandey | BCA | Codomax Digital Solutions Internship
