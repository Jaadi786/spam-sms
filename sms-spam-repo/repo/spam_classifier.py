"""SMS Spam Classification - core library.

Implements the functional requirements of the SRS:
  FR-1 Load dataset              -> DatasetLoader
  FR-2 Pre-processing            -> TextPreprocessor
  FR-3 Train/test split (75/25)  -> DataSplitter
  FR-4 Feature selection         -> BestFirstFeatureSelector (CFS merit + Best First search)
  FR-5 Spam filter algorithms    -> NaiveBayesClassifier, MultinomialNBClassifier, J48Classifier
  FR-6 Predictions               -> SpamClassifier.predict
  FR-7 Confusion matrix, accuracy, error rate, time -> ModelEvaluator, EvaluationResult
  FR-8 Compare algorithms        -> AlgorithmComparator
  FR-9 Classify a new SMS        -> SpamDetectionPipeline.classify_message
"""
from __future__ import annotations

import heapq
import re
import string
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.feature_selection import chi2
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier

DEFAULT_DATASET = Path(__file__).parent / "data" / "spam.csv"


# --------------------------------------------------------------------------- #
# FR-1  Data management
# --------------------------------------------------------------------------- #
class DatasetLoader:
    """Loads the SMS Spam Collection CSV and returns a clean two-column frame."""

    REQUIRED_COLUMNS = ("v1", "v2")

    def __init__(self, path: str | Path = DEFAULT_DATASET):
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        raw = pd.read_csv(self.path, encoding="latin-1")
        missing = [c for c in self.REQUIRED_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")
        df = raw[list(self.REQUIRED_COLUMNS)].rename(columns={"v1": "label", "v2": "text"})
        df = df.dropna().drop_duplicates().reset_index(drop=True)
        df["label"] = df["label"].str.strip().str.lower()
        df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
        return df

    @staticmethod
    def summary(df: pd.DataFrame) -> dict:
        counts = df["label"].value_counts().to_dict()
        return {"rows": len(df), "ham": counts.get("ham", 0), "spam": counts.get("spam", 0)}


# --------------------------------------------------------------------------- #
# FR-2  Pre-processing
# --------------------------------------------------------------------------- #
class TextPreprocessor:
    """Lower-case -> remove punctuation -> tokenize -> remove stop words -> lemmatize."""

    def __init__(self, stop_words: frozenset[str] = ENGLISH_STOP_WORDS):
        self.stop_words = stop_words
        self._lemmatizer = self._load_lemmatizer()

    @staticmethod
    def _load_lemmatizer():
        import nltk
        from nltk.stem import WordNetLemmatizer

        try:
            nltk.data.find("corpora/wordnet.zip")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        return WordNetLemmatizer()

    @staticmethod
    def clean(text: str) -> str:
        text = str(text).lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text)

    def remove_stop_words(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        return [self._lemmatizer.lemmatize(t) for t in tokens]

    def process(self, text: str) -> str:
        tokens = self.lemmatize(self.remove_stop_words(self.tokenize(self.clean(text))))
        return " ".join(tokens)

    def process_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["clean_text"] = out["text"].map(self.process)
        out = out[out["clean_text"].str.len() > 0].reset_index(drop=True)
        return out


# --------------------------------------------------------------------------- #
# FR-3  Train / test split
# --------------------------------------------------------------------------- #
class DataSplitter:
    """Stratified 75% training / 25% testing split."""

    def __init__(self, test_size: float = 0.25, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state

    def split(self, df: pd.DataFrame):
        train, test = train_test_split(
            df, test_size=self.test_size, random_state=self.random_state, stratify=df["label"]
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# FR-4  Feature selection: CFS subset evaluation + Best First search
# --------------------------------------------------------------------------- #
class BestFirstFeatureSelector:
    """Correlation-based Feature Subset selection searched with Best First.

    Re-implementation of Weka's CfsSubsetEval + BestFirst (forward search); there is
    no native Python / scikit-learn version. Differences from Weka: a chi-square
    pre-filter first keeps the top 300 words so the search stays fast on text, and
    correlations are Pearson correlations on word presence (Weka's CFS uses
    symmetrical uncertainty).
    Search stops after `max_stale` expansions with no improvement (Weka default 5).
    """

    def __init__(self, candidate_pool: int = 300, max_stale: int = 5, min_df: int = 3):
        self.candidate_pool = candidate_pool
        self.max_stale = max_stale
        self.vectorizer = CountVectorizer(min_df=min_df)
        self.selected_features_: list[str] = []
        self.merit_: float = 0.0
        self.vocabulary_size_: int = 0

    @staticmethod
    def _merit(k: int, sum_rcf: float, sum_rff: float) -> float:
        if k == 0:
            return 0.0
        mean_rcf = sum_rcf / k
        mean_rff = (2 * sum_rff / (k * (k - 1))) if k > 1 else 0.0
        return k * mean_rcf / np.sqrt(k + k * (k - 1) * mean_rff)

    def fit(self, texts: pd.Series, labels: pd.Series) -> "BestFirstFeatureSelector":
        counts = self.vectorizer.fit_transform(texts)
        self.vocabulary_size_ = counts.shape[1]
        y = (labels.values == "spam").astype(float)
        binary = (counts > 0).astype(float)

        scores, _ = chi2(binary, y)
        scores = np.nan_to_num(scores)
        pool = np.argsort(scores)[::-1][: self.candidate_pool]
        X = binary[:, pool].toarray()

        # correlations used by the CFS merit
        corr = np.corrcoef(np.column_stack([X, y]), rowvar=False)
        corr = np.nan_to_num(np.abs(corr))
        r_cf = corr[:-1, -1]
        r_ff = corr[:-1, :-1]

        n = len(pool)
        best_set: frozenset[int] = frozenset()
        best_merit = 0.0
        visited = {best_set}
        open_list = [(-0.0, 0, best_set, 0.0, 0.0)]
        counter, stale = 1, 0
        while open_list and stale < self.max_stale:
            neg_merit, _, subset, s_cf, s_ff = heapq.heappop(open_list)
            improved = False
            members = list(subset)
            for f in range(n):
                if f in subset:
                    continue
                child = subset | {f}
                if child in visited:
                    continue
                visited.add(child)
                c_cf = s_cf + r_cf[f]
                c_ff = s_ff + (r_ff[f, members].sum() if members else 0.0)
                merit = self._merit(len(child), c_cf, c_ff)
                heapq.heappush(open_list, (-merit, counter, child, c_cf, c_ff))
                counter += 1
                if merit > best_merit + 1e-9:
                    best_merit, best_set, improved = merit, child, True
            stale = 0 if improved else stale + 1

        names = self.vectorizer.get_feature_names_out()
        self.selected_features_ = sorted(names[pool[list(best_set)]].tolist())
        self.merit_ = float(best_merit)
        return self

    def transform_vectorizer(self) -> CountVectorizer:
        """A vectorizer restricted to the selected features."""
        return CountVectorizer(vocabulary=self.selected_features_)


# --------------------------------------------------------------------------- #
# FR-5 / FR-6  Spam filter algorithms
# --------------------------------------------------------------------------- #
class SpamClassifier(ABC):
    """Common interface for every spam filter algorithm."""

    name: str = "classifier"

    def __init__(self):
        self.model = self._build()
        self.train_time_: float = 0.0
        self.predict_time_: float = 0.0

    @abstractmethod
    def _build(self):
        ...

    def _prepare(self, X):
        return X

    def train(self, X, y) -> "SpamClassifier":
        start = time.perf_counter()
        self.model.fit(self._prepare(X), y)
        self.train_time_ = time.perf_counter() - start
        return self

    def predict(self, X) -> np.ndarray:
        start = time.perf_counter()
        pred = self.model.predict(self._prepare(X))
        self.predict_time_ = time.perf_counter() - start
        return pred


class NaiveBayesClassifier(SpamClassifier):
    """Gaussian Naive Bayes - closest scikit-learn equivalent of Weka 'NaiveBayes'."""

    name = "Naive Bayes"

    def _build(self):
        return GaussianNB()

    def _prepare(self, X):
        return X.toarray() if hasattr(X, "toarray") else X


class MultinomialNBClassifier(SpamClassifier):
    """Multinomial Naive Bayes - scikit-learn equivalent of Weka 'NaiveBayesMultinomial'."""

    name = "Naive Bayes Multinomial"

    def _build(self):
        return MultinomialNB()


class J48Classifier(SpamClassifier):
    """Entropy (information gain) decision tree - closest scikit-learn equivalent of Weka J48 (C4.5).

    J48 has no native Python / scikit-learn version. C4.5/J48 additionally uses gain
    ratio and post-pruning; here
    min_samples_leaf=2 matches J48's default minimum of 2 instances per leaf.
    """

    name = "J48 (Decision Tree)"

    def _build(self):
        return DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=42)


# --------------------------------------------------------------------------- #
# FR-7  Evaluation
# --------------------------------------------------------------------------- #
@dataclass
class EvaluationResult:
    algorithm: str
    accuracy: float
    error_rate: float
    confusion: list[list[int]]
    train_time: float
    predict_time: float
    labels: list[str] = field(default_factory=lambda: ["ham", "spam"])

    def as_row(self) -> dict:
        return {
            "Algorithm": self.algorithm,
            "Accuracy (%)": round(self.accuracy * 100, 2),
            "Error rate (%)": round(self.error_rate * 100, 2),
            "Train time (s)": round(self.train_time, 4),
            "Predict time (s)": round(self.predict_time, 4),
        }


class ModelEvaluator:
    """Builds the confusion matrix and computes accuracy, error rate and time."""

    LABELS = ["ham", "spam"]

    def evaluate(self, classifier: SpamClassifier, y_true, y_pred) -> EvaluationResult:
        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=self.LABELS)
        return EvaluationResult(
            algorithm=classifier.name,
            accuracy=acc,
            error_rate=1 - acc,
            confusion=cm.tolist(),
            train_time=classifier.train_time_,
            predict_time=classifier.predict_time_,
        )


# --------------------------------------------------------------------------- #
# FR-8  Comparison
# --------------------------------------------------------------------------- #
class AlgorithmComparator:
    """Ranks evaluation results and picks the best algorithm."""

    def compare(self, results: list[EvaluationResult]) -> pd.DataFrame:
        table = pd.DataFrame([r.as_row() for r in results])
        return table.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)

    def best(self, results: list[EvaluationResult]) -> EvaluationResult:
        return max(results, key=lambda r: (r.accuracy, -r.train_time))


# --------------------------------------------------------------------------- #
# Coordinator
# --------------------------------------------------------------------------- #
class SpamDetectionPipeline:
    """Runs the complete workflow: load -> pre-process -> split -> select -> train -> test -> evaluate."""

    def __init__(self, dataset_path: str | Path = DEFAULT_DATASET):
        self.loader = DatasetLoader(dataset_path)
        self.preprocessor = TextPreprocessor()
        self.splitter = DataSplitter()
        self.selector = BestFirstFeatureSelector()
        self.evaluator = ModelEvaluator()
        self.comparator = AlgorithmComparator()
        self.classifiers: list[SpamClassifier] = [
            NaiveBayesClassifier(),
            MultinomialNBClassifier(),
            J48Classifier(),
        ]
        self.data: pd.DataFrame | None = None
        self.processed: pd.DataFrame | None = None
        self.train_df = self.test_df = None
        self.vectorizer: CountVectorizer | None = None
        self.results: list[EvaluationResult] = []

    def load_dataset(self) -> pd.DataFrame:
        self.data = self.loader.load()
        return self.data

    # Each step runs any missing earlier step first, so a step can be requested directly.
    def preprocess(self) -> pd.DataFrame:
        if self.data is None:
            self.load_dataset()
        self.processed = self.preprocessor.process_frame(self.data)
        return self.processed

    def split_dataset(self):
        if self.processed is None:
            self.preprocess()
        self.train_df, self.test_df = self.splitter.split(self.processed)
        return self.train_df, self.test_df

    def select_features(self) -> list[str]:
        if self.train_df is None:
            self.split_dataset()
        self.selector.fit(self.train_df["clean_text"], self.train_df["label"])
        self.vectorizer = self.selector.transform_vectorizer()
        return self.selector.selected_features_

    def train_and_test(self) -> list[EvaluationResult]:
        if self.vectorizer is None:
            self.select_features()
        X_train = self.vectorizer.transform(self.train_df["clean_text"])
        X_test = self.vectorizer.transform(self.test_df["clean_text"])
        y_train, y_test = self.train_df["label"], self.test_df["label"]
        self.results = []
        for clf in self.classifiers:
            clf.train(X_train, y_train)
            y_pred = clf.predict(X_test)
            self.results.append(self.evaluator.evaluate(clf, y_test, y_pred))
        return self.results

    def run(self) -> list[EvaluationResult]:
        self.load_dataset()
        self.preprocess()
        self.split_dataset()
        self.select_features()
        return self.train_and_test()

    def best_classifier(self) -> SpamClassifier:
        best = self.comparator.best(self.results)
        return next(c for c in self.classifiers if c.name == best.algorithm)

    def classify_message(self, message: str, classifier: SpamClassifier | None = None) -> str:
        if not message or not message.strip():
            raise ValueError("Message is empty")
        if not self.results:
            self.train_and_test()
        clf = classifier or self.best_classifier()
        cleaned = self.preprocessor.process(message)
        if not cleaned:
            raise ValueError("The message has no meaningful words after pre-processing.")
        X = self.vectorizer.transform([cleaned])
        return str(clf.predict(X)[0])
