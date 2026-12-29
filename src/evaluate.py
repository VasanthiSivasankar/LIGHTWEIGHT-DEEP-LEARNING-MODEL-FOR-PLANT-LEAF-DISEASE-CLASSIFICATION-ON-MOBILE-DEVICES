"""Compare TFLite models on the held-out test set."""
import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from data import load_image, split_files
from predict import TFLiteModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    _, splits = split_files(args.data)
    results = {}
    for name in ("float32", "int8"):
        path = f"models/model_{name}.tflite"
        model = TFLiteModel(path)
        truth, preds, times = [], [], []
        for file, label in splits["test"]:
            image = load_image(file)
            start = time.perf_counter()
            preds.append(int(np.argmax(model(image))))
            times.append((time.perf_counter() - start) * 1000)
            truth.append(label)
        results[name] = {
            "accuracy": float(accuracy_score(truth, preds)),
            "macro_f1": float(f1_score(truth, preds, average="macro")),
            "size_mb": os.path.getsize(path) / 1e6,
            "latency_ms": float(np.median(times)),
        }
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
