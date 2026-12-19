"""Multinomial logistic (softmax) regression trained with Adagrad. Pure Python."""
import json
import math
import random

from .features import extract


class SoftmaxModel:
    def __init__(self, labels, weights=None, bias=None):
        self.labels = list(labels)
        self.w = weights or {l: {} for l in self.labels}
        self.b = bias or {l: 0.0 for l in self.labels}

    def scores(self, feats):
        return {l: self.b[l] + sum(self.w[l].get(f, 0.0) * v for f, v in feats.items())
                for l in self.labels}

    def predict_proba(self, text):
        ng = tuple(getattr(self, "meta", {}).get("hyperparameters", {}).get("ngram_range", (1, 4)))
        s = self.scores(extract(text, ngram_range=ng))
        m = max(s.values())
        e = {l: math.exp(v - m) for l, v in s.items()}
        z = sum(e.values())
        return {l: e[l] / z for l in self.labels}

    @classmethod
    def train(cls, texts, labels, epochs=20, lr=0.5, l2=1e-4, seed=13, ngram_range=(1, 4)):
        label_set = sorted(set(labels))
        model = cls(label_set)
        model.meta = {"hyperparameters": {"ngram_range": list(ngram_range)}}
        data = [(extract(t, ngram_range=ngram_range), y) for t, y in zip(texts, labels)]
        g2 = {l: {} for l in label_set}
        g2b = {l: 1e-8 for l in label_set}
        rng = random.Random(seed)
        for _ in range(epochs):
            rng.shuffle(data)
            for feats, y in data:
                s = model.scores(feats)
                m = max(s.values())
                e = {l: math.exp(v - m) for l, v in s.items()}
                z = sum(e.values())
                for l in label_set:
                    grad = e[l] / z - (1.0 if l == y else 0.0)
                    wl, gl = model.w[l], g2[l]
                    for f, v in feats.items():
                        g = grad * v + l2 * wl.get(f, 0.0)
                        gl[f] = gl.get(f, 1e-8) + g * g
                        wl[f] = wl.get(f, 0.0) - lr * g / math.sqrt(gl[f])
                    g2b[l] += grad * grad
                    model.b[l] -= lr * grad / math.sqrt(g2b[l])
        # prune near-zero weights to keep the model file small
        for l in label_set:
            model.w[l] = {f: round(v, 5) for f, v in model.w[l].items() if abs(v) > 1e-4}
        return model

    def save(self, path, meta=None):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"labels": self.labels, "bias": self.b, "weights": self.w,
                       "meta": meta or {}}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        m = cls(d["labels"], d["weights"], d["bias"])
        m.meta = d.get("meta", {})
        return m
