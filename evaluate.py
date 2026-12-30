"""
Evaluate a checkpoint as an anomaly detector on a labelled image set.

Usage:
    python evaluate.py --model models/CAE_89%_breast_model_18_08.h5 \
                       --normal  data/BUSI/normal \
                       --abnormal data/BUSI/malignant data/BUSI/benign \
                       --app-threshold 0.003288 \
                       --out results/breast.json

Why this exists: the repository shipped four checkpoints whose filenames carry
accuracy figures, with no code that produces them and no record of the data they
were measured on. AUROC is reported here because it does not depend on the
threshold, so it measures whether reconstruction error separates the classes at
all -- independently of whether the hard-coded threshold is well chosen. The
accuracy at that hard-coded threshold is reported separately, which is the
number that tells you whether the deployed app behaves sensibly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import cae                      # noqa: E402
from preprocess import load_folder   # noqa: E402


def summarise(x: np.ndarray) -> dict:
    if x.size == 0:
        return {}
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {
        "n": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "p5": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
        "p75": float(q[3]), "p95": float(q[4]),
    }


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC via the rank identity; ties handled by average ranks."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    s = scores[order]
    i = 0
    while i < len(s):                      # average ranks within tied groups
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int(labels.sum())
    return float((precision * y).sum() / n_pos) if n_pos else float("nan")


def at_threshold(scores: np.ndarray, labels: np.ndarray, t: float) -> dict:
    pred = (scores > t).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    total = tp + tn + fp + fn
    return {
        "threshold": float(t), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / total if total else float("nan"),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Threshold maximising Youden's J, reported for comparison only."""
    best, result = -np.inf, {}
    for t in np.unique(scores):
        m = at_threshold(scores, labels, t)
        j = m["sensitivity"] + m["specificity"] - 1
        if np.isfinite(j) and j > best:
            best, result = j, {**m, "youden_j": float(j)}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--normal", nargs="+", required=True,
                    help="folder(s) of images the model should call normal")
    ap.add_argument("--abnormal", nargs="+", required=True,
                    help="folder(s) of images the model should flag")
    ap.add_argument("--app-threshold", type=float, default=None,
                    help="the threshold hard-coded in app.py for this organ")
    ap.add_argument("--limit", type=int, default=None, help="cap images per folder (for a quick run)")
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    args = ap.parse_args()

    model = cae.load_model(args.model)

    def score(folders):
        parts, skipped = [], 0
        for f in folders:
            batch, _, bad = load_folder(f, args.limit)
            skipped += bad
            if len(batch):
                parts.append(cae.reconstruction_error(model, batch))
        return (np.concatenate(parts) if parts else np.empty(0)), skipped

    neg, bad_neg = score(args.normal)
    pos, bad_pos = score(args.abnormal)
    if neg.size == 0 or pos.size == 0:
        print("error: need readable images in both --normal and --abnormal", file=sys.stderr)
        return 1

    scores = np.concatenate([neg, pos])
    labels = np.concatenate([np.zeros(len(neg), int), np.ones(len(pos), int)])

    report = {
        "model": Path(args.model).name,
        "parameters": cae.count_parameters(model),
        "n_normal": int(len(neg)), "n_abnormal": int(len(pos)),
        "unreadable_files": int(bad_neg + bad_pos),
        "error_normal": summarise(neg),
        "error_abnormal": summarise(pos),
        "auroc": roc_auc(scores, labels),
        "average_precision": average_precision(scores, labels),
        "prevalence": float(labels.mean()),
        "best_threshold_youden": best_threshold(scores, labels),
    }
    if args.app_threshold is not None:
        report["at_app_threshold"] = at_threshold(scores, labels, args.app_threshold)

    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
