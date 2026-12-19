"""Feature extraction for the Adaptive Hinglish Router. Pure Python, no dependencies."""
import math
import re
import unicodedata

from .lexicon import ENGLISH, HINDI_ROMAN

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")
TOKEN = re.compile(r"[\u0900-\u097F]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text):
    return TOKEN.findall(normalize(text).lower())


def script_of(tok):
    if DEVANAGARI.search(tok):
        return "deva"
    if LATIN.search(tok):
        return "latin"
    return "num"


def extract(text, ngram_range=(1, 4)):
    """Return a sparse feature dict {name: value}, L2-normalised."""
    toks = tokens(text)
    feats = {}

    def add(name, val=1.0):
        feats[name] = feats.get(name, 0.0) + val

    lo, hi = ngram_range
    for t in toks:
        add("w=" + t)
        padded = "<" + t + ">"
        for n in range(lo, hi + 1):
            for i in range(len(padded) - n + 1):
                add("c%d=%s" % (n, padded[i:i + n]))
    for a, b in zip(toks, toks[1:]):
        add("b=" + a + "_" + b)

    # script features
    scripts = [script_of(t) for t in toks if script_of(t) != "num"]
    n = max(len(scripts), 1)
    deva = scripts.count("deva") / n
    latin = scripts.count("latin") / n
    add("s:deva_bucket=%d" % round(deva * 4), 3.0)
    add("s:latin_bucket=%d" % round(latin * 4), 3.0)
    if deva > 0 and latin > 0:
        add("s:mixed_script", 3.0)
    add("len_bucket=%d" % min(len(toks), 12))

    # lexicon features (romanised tokens only)
    en = sum(1 for t in toks if t in ENGLISH and t not in HINDI_ROMAN)
    hi = sum(1 for t in toks if t in HINDI_ROMAN and t not in ENGLISH)
    add("lex:en=%d" % min(en, 3), 2.0)
    add("lex:hi=%d" % min(hi, 3), 2.0)
    if en and hi:
        add("lex:both", 3.0)
    if deva > 0 and en:
        add("lex:deva_plus_en", 3.0)

    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}
