"""Train the router on data/train.jsonl and pick the escalation threshold tau.

tau is chosen from 5-fold out-of-fold predictions on the TRAINING set only
(the held-out test set is never used for any choice): the lowest tau at which
out-of-fold accuracy on non-escalated items reaches TARGET.

python scripts/train.py
"""
import json
import os
import random
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from router.model import SoftmaxModel  # noqa: E402

TARGET = 0.97
GRID = [round(0.40 + 0.05 * i, 2) for i in range(12)]  # 0.40 .. 0.95
FOLDS = 5
HYPER = dict(epochs=30, lr=1.0, l2=1e-5, seed=13, ngram_range=(1, 3))


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def choose_tau(oof):
    sweep = []
    for tau in GRID:
        kept = [(p, y) for p, c, y in oof if c >= tau]
        acc = sum(p == y for p, y in kept) / len(kept) if kept else 1.0
        sweep.append({"tau": tau, "escalation_rate": 1 - len(kept) / len(oof), "acc_confident": acc})
    chosen = next((s["tau"] for s in sweep if s["acc_confident"] >= TARGET), GRID[-1])
    return chosen, sweep


def main():
    t0 = time.time()
    rows = load(os.path.join(ROOT, "data", "train.jsonl"))
    rng = random.Random(7)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    oof = []
    for k in range(FOLDS):
        held = set(idx[k::FOLDS])
        tr = [rows[i] for i in idx if i not in held]
        m = SoftmaxModel.train([r["text"] for r in tr], [r["label"] for r in tr], **HYPER)
        for i in held:
            p = m.predict_proba(rows[i]["text"])
            lab = max(p, key=p.get)
            oof.append((lab, p[lab], rows[i]["label"]))
    cv_acc = sum(p == y for p, _, y in oof) / len(oof)
    tau, sweep = choose_tau(oof)
    model = SoftmaxModel.train([r["text"] for r in rows], [r["label"] for r in rows], **HYPER)
    meta = {"tau": tau, "tau_target_acc_confident": TARGET, "cv_folds": FOLDS,
            "cv_accuracy": round(cv_acc, 4), "cv_tau_sweep": sweep, "hyperparameters": HYPER,
            "train_rows": len(rows), "features": sum(len(w) for w in model.w.values())}
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    model.save(os.path.join(ROOT, "models", "router.json"), meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "cv_tau_sweep"}, indent=2))
    print("seconds: %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
