# SMS Spam Classification

Compares three spam filters (Naive Bayes, Naive Bayes Multinomial, Decision Tree/J48-style) on the SMS Spam Collection dataset, with an 8-page Streamlit interface.

Pipeline: load -> pre-process (lowercase, punctuation, tokenize, stop words, lemmatize) -> stratified 75/25 split -> CFS + Best First feature selection -> train/test -> confusion matrix, accuracy, error rate, timing -> compare -> classify a new SMS.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # web interface
python run_pipeline.py        # command-line run
```

Python 3.11 or 3.12. The first run downloads the NLTK WordNet data automatically.

## Results (test set, 1,288 messages)

| Algorithm | Accuracy |
| --- | --- |
| Naive Bayes | 97.36% |
| J48 (Decision Tree) | 96.04% |
| Naive Bayes Multinomial | 95.81% |

## Dataset

SMS Spam Collection (UCI Machine Learning Repository), 5,572 messages, 5,169 unique after de-duplication.
