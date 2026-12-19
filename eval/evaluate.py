"""Evaluate baselines and the router on the held-out test set (data/test.jsonl).

The test set is never used for training or for choosing tau. Writes
results/metrics.json and results/RESULTS.md.

python eval/evaluate.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from router.features import DEVANAGARI, LATIN, tokens  # noqa: E402
from router.lexicon import ENGLISH, HINDI_ROMAN  # noqa: E402
from router.router import Router  # noqa: E402

LABELS = ["english", "hindi", "hinglish"]


def baseline_script(text):
    """Common naive rule: Devanagari text is Hindi, anything else is English."""
    d, l = len(DEVANAGARI.findall(text)), len(LATIN.findall(text))
    return "hindi" if d > l else "english"


def baseline_keywords(text):
    """Script rule plus hand-written word lists (same lists the router uses as features)."""
    toks = tokens(text)
    has_deva = any(DEVANAGARI.search(t) for t in toks)
    has_latin = any(LATIN.search(t) for t in toks)
    if has_deva and has_latin:
        return "hinglish"
    if has_deva:
        return "hindi"
    en = sum(1 for t in toks if t in ENGLISH and t not in HINDI_ROMAN)
    hi = sum(1 for t in toks if t in HINDI_ROMAN and t not in ENGLISH)
    if en and hi:
        return "hinglish"
    if hi:
        return "hindi"
    return "english"


def report(gold, pred):
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    per = {}
    for l in LABELS:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[l] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "support": tp + fn}
    macro = sum(v["f1"] for v in per.values()) / len(LABELS)
    cm = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    return {"accuracy": round(acc, 4), "macro_f1": round(macro, 4), "per_class": per, "confusion": cm}


def pct(x):
    return "%.1f%%" % (100 * x)


def main():
    with open(os.path.join(ROOT, "data", "test.jsonl"), encoding="utf-8") as fh:
        test = [json.loads(l) for l in fh if l.strip()]
    router = Router()
    tau = router.tau
    gold = [r["label"] for r in test]
    routed = [router.route(r["text"]) for r in test]
    systems = {
        "baseline_script_rule": [baseline_script(r["text"]) for r in test],
        "baseline_keyword_rule": [baseline_keywords(r["text"]) for r in test],
        "router": [x["label"] for x in routed],
    }
    out = {"n_test": len(test), "tau": tau, "systems": {}}
    for name, pred in systems.items():
        rep = report(gold, pred)
        slices = defaultdict(dict)
        for field in ("difficulty", "script"):
            groups = defaultdict(list)
            for i, r in enumerate(test):
                groups[r.get(field, "n/a")].append(i)
            for g, ix in groups.items():
                slices[field][g] = {"n": len(ix), "accuracy": round(
                    sum(gold[i] == pred[i] for i in ix) / len(ix), 4)}
        rep["slices"] = slices
        out["systems"][name] = rep

    conf = [x["confidence"] for x in routed]
    pred = systems["router"]
    kept = [i for i in range(len(test)) if conf[i] >= tau]
    errors = [i for i in range(len(test)) if pred[i] != gold[i]]
    caught = [i for i in errors if conf[i] < tau]
    out["escalation"] = {
        "tau": tau,
        "escalation_rate": round(1 - len(kept) / len(test), 4),
        "accuracy_on_confident": round(sum(pred[i] == gold[i] for i in kept) / len(kept), 4) if kept else None,
        "router_errors": len(errors),
        "errors_escalated": len(caught),
        "errors_sent_to_fast_path": len(errors) - len(caught),
    }
    sweep = []
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        k = [i for i in range(len(test)) if conf[i] >= t]
        sweep.append({"tau": t, "escalation_rate": round(1 - len(k) / len(test), 4),
                      "accuracy_on_confident": round(sum(pred[i] == gold[i] for i in k) / len(k), 4) if k else None})
    out["threshold_sweep_report_only"] = sweep
    out["router_errors_examples"] = [{"text": test[i]["text"], "gold": gold[i], "pred": pred[i],
                                      "confidence": conf[i]} for i in errors]

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    s = out["systems"]
    esc = out["escalation"]
    lines = ["# Results on the held-out test set", "",
             "Test set: %d utterances (70 per label, %d marked hard). Never used for training or for choosing tau." % (
                 len(test), sum(1 for r in test if r.get("difficulty") == "hard")), "",
             "| System | Accuracy | Macro F1 | Accuracy on hard items |", "|---|---|---|---|"]
    names = {"baseline_script_rule": "Baseline: script rule (Devanagari = Hindi, else English)",
             "baseline_keyword_rule": "Baseline: script + keyword lists",
             "router": "Adaptive Hinglish Router (no escalation)"}
    for k, v in s.items():
        lines.append("| %s | %s | %.3f | %s |" % (names[k], pct(v["accuracy"]), v["macro_f1"],
                                                 pct(v["slices"]["difficulty"].get("hard", {}).get("accuracy", 0))))
    lines += ["", "## Escalation at tau = %.2f (chosen by cross-validation on training data)" % tau, "",
              "- Escalated to the large path: %s of utterances" % pct(esc["escalation_rate"]),
              "- Accuracy on the utterances kept on the fast path: %s" % pct(esc["accuracy_on_confident"]),
              "- Router errors: %d, of which %d were escalated and %d reached the fast path" % (
                  esc["router_errors"], esc["errors_escalated"], esc["errors_sent_to_fast_path"]), "",
              "## Router confusion matrix (rows = gold, columns = predicted)", "",
              "| | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for g in LABELS:
        lines.append("| %s | " % g + " | ".join(str(s["router"]["confusion"][g][p]) for p in LABELS) + " |")
    lines += ["", "## Router accuracy by script", ""]
    for g, v in sorted(s["router"]["slices"]["script"].items()):
        lines.append("- %s: %s (n=%d)" % (g, pct(v["accuracy"]), v["n"]))
    with open(os.path.join(ROOT, "results", "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
