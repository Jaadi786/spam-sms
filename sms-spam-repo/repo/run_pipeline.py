"""Command-line run of the full pipeline. Prints and saves results to results.json."""
import json
from pathlib import Path

from spam_classifier import DatasetLoader, SpamDetectionPipeline


def main():
    p = SpamDetectionPipeline()
    raw_rows = len(__import__("pandas").read_csv(p.loader.path, encoding="latin-1"))
    df = p.load_dataset()
    print("Loaded:", DatasetLoader.summary(df), "| raw rows:", raw_rows)
    processed = p.preprocess()
    print("After pre-processing:", len(processed), "messages")
    train, test = p.split_dataset()
    print("Train/Test:", len(train), "/", len(test))
    feats = p.select_features()
    print(f"Vocabulary {p.selector.vocabulary_size_} -> selected {len(feats)} features (merit {p.selector.merit_:.3f})")
    results = p.train_and_test()
    table = p.comparator.compare(results)
    print(table.to_string(index=False))
    for r in results:
        print(r.algorithm, "confusion [ham,spam]:", r.confusion)
    best = p.comparator.best(results)
    print("Best:", best.algorithm)
    samples = {
        "WINNER!! You have won a free prize. Call 09061701461 to claim now": None,
        "Hey, are we still meeting for lunch tomorrow?": None,
    }
    for s in samples:
        samples[s] = p.classify_message(s)
        print(repr(s), "->", samples[s])

    out = {
        "raw_rows": raw_rows,
        "loaded": DatasetLoader.summary(df),
        "processed_rows": len(processed),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_spam": int((train.label == "spam").sum()),
        "test_spam": int((test.label == "spam").sum()),
        "vocabulary_size": p.selector.vocabulary_size_,
        "selected_features": feats,
        "merit": p.selector.merit_,
        "results": [r.__dict__ for r in results],
        "best": best.algorithm,
        "samples": samples,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
