"""Merge raw files, clean, dedupe, balance, check leakage, split dev, export Adaption files.

python scripts/build_dataset.py
"""
import csv
import json
import os
import random
import re
import sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from router.features import normalize  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
PROMPT = ("Classify the language of this utterance as hindi, english or hinglish. "
          "Reply with one word.\nUtterance: {text}")
LABELS = ("english", "hindi", "hinglish")
SEED = 42
NEAR_DUP = 0.8  # Jaccard on character 3-grams


def key(text):
    t = normalize(text).lower()
    return re.sub(r"[^\w\s]", "", t).strip()


def shingles(text):
    t = " " + key(text) + " "
    return {t[i:i + 3] for i in range(len(t) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


CANON = ["banking_upi", "food_delivery", "rides_travel", "train_flight", "telecom_recharge",
         "health_pharmacy", "shopping_returns", "weather", "small_talk", "education_exams",
         "government_services", "home_services", "music_entertainment", "complaints_support",
         "reminders_family", "agriculture_mandi", "jobs"]


def canon_domain(d):
    d = re.sub(r"[^a-z]+", "_", (d or "").lower()).strip("_")
    d = {"agriculture_market_prices": "agriculture_mandi", "entertainment": "music_entertainment"}.get(d, d)
    for c in CANON:
        if d == c or d == c.split("_")[0] or c.startswith(d) or d.startswith(c):
            return c
    return d


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                r["text"] = normalize(r["text"])
                r["domain"] = canon_domain(r.get("domain"))
                rows.append(r)
    return rows


def dedupe(rows, against=()):
    """Drop exact (normalised) duplicates and near-duplicates, within rows and vs `against`."""
    kept, kept_sh, dropped = [], [], Counter()
    ref = [shingles(r["text"]) for r in against]
    ref_keys = {key(r["text"]) for r in against}
    seen = set()
    for r in rows:
        k = key(r["text"])
        if not k:
            dropped["empty"] += 1
            continue
        if k in seen:
            dropped["exact_dup"] += 1
            continue
        if k in ref_keys:
            dropped["exact_in_test"] += 1
            continue
        sh = shingles(r["text"])
        if any(jaccard(sh, o) >= NEAR_DUP for o in ref):
            dropped["near_dup_of_test"] += 1
            continue
        if any(jaccard(sh, o) >= NEAR_DUP for o in kept_sh):
            dropped["near_dup"] += 1
            continue
        seen.add(k)
        kept.append(r)
        kept_sh.append(sh)
    return kept, dropped


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_adaption(stem, rows):
    pc = [{"prompt": PROMPT.format(text=r["text"]), "completion": r["label"]} for r in rows]
    write_jsonl(stem + ".jsonl", pc)
    with open(stem + ".csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["prompt", "completion"], quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(pc)


def main():
    rng = random.Random(SEED)
    test_raw = load(os.path.join(RAW, "test_heldout.jsonl"))
    test, tdrop = dedupe(test_raw)
    train_raw = []
    for name in sorted(os.listdir(RAW)):
        if name.startswith("train_") and name.endswith(".jsonl"):
            for r in load(os.path.join(RAW, name)):
                r["source_file"] = name
                train_raw.append(r)
    rng.shuffle(train_raw)
    train_all, drop = dedupe(train_raw, against=test)

    by_label = {l: [r for r in train_all if r["label"] == l] for l in LABELS}
    n = min(len(v) for v in by_label.values())
    train = []
    for l in LABELS:
        rows = by_label[l]
        rng.shuffle(rows)
        train.extend(rows[:n])
    rng.shuffle(train)

    out = os.path.join(ROOT, "data")
    write_jsonl(os.path.join(out, "train.jsonl"), train)
    write_jsonl(os.path.join(out, "test.jsonl"), test)
    ad = os.path.join(out, "adaption")
    os.makedirs(ad, exist_ok=True)
    write_adaption(os.path.join(ad, "adaption_train"), train)
    write_adaption(os.path.join(ad, "adaption_test"), test)

    # final leakage check
    tk = {key(r["text"]) for r in test}
    leaks = sum(1 for r in train if key(r["text"]) in tk)
    assert leaks == 0, "test leakage"

    stats = {
        "raw_train_rows": len(train_raw),
        "train_dropped": dict(drop),
        "unique_train_before_balance": {l: len(v) for l, v in by_label.items()},
        "train_rows_balanced": len(train),
        "train_per_label": dict(Counter(r["label"] for r in train)),
        "train_per_script": dict(Counter(r.get("script") for r in train)),
        "train_per_domain_count": len(Counter(r.get("domain") for r in train)),
        "test_rows": len(test), "test_dropped": dict(tdrop),
        "test_per_label": dict(Counter(r["label"] for r in test)),
        "test_per_difficulty": dict(Counter(r.get("difficulty") for r in test)),
        "exact_test_leaks_in_train": leaks,
        "near_dup_threshold_jaccard_char3": NEAR_DUP,
    }
    with open(os.path.join(out, "dataset_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
