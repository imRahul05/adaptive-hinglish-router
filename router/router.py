"""Adaptive Hinglish Router.

Classifies an utterance as hindi / english / hinglish with a confidence score.
Confident predictions go to a small, language-specific fast path; low-confidence
ones escalate (to a large model, or by asking the user to repeat).

Usage:  python -m router.router "mera order cancel kar do"
"""
import json
import os
import sys

from .model import SoftmaxModel

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "router.json")


class Router:
    def __init__(self, model_path=DEFAULT_MODEL, tau=None):
        self.model = SoftmaxModel.load(model_path)
        self.tau = tau if tau is not None else self.model.meta.get("tau", 0.6)

    def classify(self, text):
        probs = self.model.predict_proba(text)
        label = max(probs, key=probs.get)
        return label, probs[label], probs

    def route(self, text):
        label, conf, probs = self.classify(text)
        escalate = conf < self.tau
        return {
            "text": text,
            "label": label,
            "confidence": round(conf, 4),
            "probs": {k: round(v, 4) for k, v in probs.items()},
            "route": "escalate" if escalate else "fast_path:" + label,
        }


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    r = Router()
    for text in argv[1:]:
        print(json.dumps(r.route(text), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
