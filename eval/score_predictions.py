"""Score another model's predictions (e.g. the Adaption fine-tune) on the same held-out test set.

Input: a CSV or JSONL with one row per test item, in test-set order, with a column
`prediction` (raw model reply). Optional column `prompt` or `text` is checked against
the test set so rows cannot be misaligned.

python eval/score_predictions.py predictions.csv --name adaption_qwen3_4b
"""
import argparse
import csv
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from eval.evaluate import LABELS, report  # noqa: E402


def parse_label(reply):
    m = re.search(r"\b(hinglish|hindi|english)\b", (reply or "").lower())
    return m.group(1) if m else "invalid"


def load_rows(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--name", default="external_model")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "data", "test.jsonl"), encoding="utf-8") as fh:
        test = [json.loads(l) for l in fh if l.strip()]
    rows = load_rows(a.predictions)
    if len(rows) != len(test):
        sys.exit("expected %d rows, got %d" % (len(test), len(rows)))
    for r, t in zip(rows, test):
        src = r.get("text") or r.get("prompt") or ""
        if src and t["text"] not in src:
            sys.exit("row mismatch: %r vs %r" % (src[:60], t["text"][:60]))
    gold = [t["label"] for t in test]
    pred = [parse_label(r.get("prediction")) for r in rows]
    rep = report(gold, pred)
    rep["invalid_replies"] = pred.count("invalid")
    hard = [i for i, t in enumerate(test) if t.get("difficulty") == "hard"]
    rep["hard_accuracy"] = round(sum(gold[i] == pred[i] for i in hard) / len(hard), 4) if hard else None
    out = os.path.join(ROOT, "results", "metrics_%s.json" % a.name)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps({k: rep[k] for k in ("accuracy", "macro_f1", "hard_accuracy", "invalid_replies")}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
