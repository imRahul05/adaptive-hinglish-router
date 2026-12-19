# Adaptive Hinglish Router

Adaptive Hinglish Router decides, for each speech-to-text utterance, whether it is **Hindi**, **English** or **Hinglish** (code-mixed), and attaches a confidence score to that decision. Confident utterances go to a small, cheap path, such as a language-specific ASR or NLU pipeline. Low-confidence utterances escalate to a large model, or the app asks the user to repeat. User corrections are logged and feed dataset v2 and the next round of training. The repo has two parts: a dependency-free Python reference router you can run anywhere, and a small instruction model fine-tuned on [Adaption](https://adaptionlabs.ai) for the same task.

Built by Rahul Kumar ([imRahul05](https://github.com/imRahul05)) for the Anvita x Adaption challenge on HackCulture, theme "Build, Customize & Release Your Model".

## Why

People in India rarely speak one language per sentence. "Mera UPI payment fail ho gaya, refund kab aayega?" is normal speech, and it is neither clean Hindi nor clean English. The problem came up while building [Vaani](https://github.com/imRahul05/vaani-speech-to-text), a speech-to-text app, where Hinglish input is a common case that a single-language pipeline handles poorly.

When a voice product sends an utterance to the wrong pipeline, two things go wrong:

- **Errors.** An English-only ASR or NLU model mangles Hindi words written in Latin script; a Hindi-only model mangles English terms such as "refund", "OTP" or "booking".
- **Wasted compute.** Sending everything to a large multilingual model is safe but expensive. Most utterances are easy and do not need it.

A common shortcut is the rule "Devanagari script means Hindi, otherwise English". It fails on exactly the cases that matter: romanized Hindi and Hinglish typed or transcribed in Latin script. A router with a calibrated confidence score lets the easy cases stay cheap and sends only the uncertain ones to the expensive path.

## Architecture

```mermaid
flowchart LR
    A[ASR transcript] --> B[Feature extraction<br/>char n-grams, words,<br/>script and word-list features]
    B --> C[Softmax regression<br/>hindi / english / hinglish]
    C --> D{top prob >= tau?}
    D -- yes --> E[Small path<br/>language-specific ASR / NLU]
    D -- no --> F[Escalate<br/>large model or ask to repeat]
    E --> G[User corrections]
    F --> G
    G --> H[Dataset v2] --> I[Retrain]
```

Plain-text version:

```
ASR text -> features -> softmax regression -> p(hindi), p(english), p(hinglish)
                                                   |
                         max p >= tau ? -----------+----------- no
                              |                                  |
                     small, cheap path                 escalate: large model
                  (language-specific ASR/NLU)            or ask user to repeat
                              |                                  |
                              +------> corrections -> dataset v2 -> retrain
```

- **Features** (`router/features.py`): character 1-3 grams, word unigrams and bigrams, script features (share of Devanagari and Latin tokens, mixed script), and counts from two small hand-written word lists in `router/lexicon.py` (common romanised Hindi words, common English words).
- **Model** (`router/model.py`): multinomial logistic (softmax) regression, trained from scratch in pure Python.
- **Router** (`router/router.py`): wraps the model; confidence is the top class probability. Below the threshold tau the router returns `escalate`.
- **Baselines** (`eval/evaluate.py`): (1) the common rule "Devanagari script -> hindi, otherwise english"; (2) the same rule plus the two word lists (Hindi words only -> hindi, both -> hinglish).
- **Threshold**: tau is picked by 5-fold cross-validation on the training set only, as the lowest value where cross-validated accuracy on non-escalated items reaches 97%.
- **Adapted model** (part b): Qwen/Qwen3.5-4B with a LoRA adapter (rank 32) trained on Adaption with AutoScientist SFT on the same 1,434 training rows and original labels. It is scored on the same held-out test set with `eval/run_model_predictions.py` and `eval/score_predictions.py`, run on a free Kaggle T4 GPU (`eval/kaggle_score_adaption_model.ipynb`).

## Quickstart

Pure Python 3.9+, no dependencies to install.

```bash
git clone {{GITHUB_LINK}}
cd adaptive-hinglish-router

# 1. Build the dataset: merge, clean, dedupe, balance, split, leakage check, export
python scripts/build_dataset.py

# 2. Train the router (writes models/router.json)
python scripts/train.py

# 3. Evaluate baseline vs router (writes results/metrics.json and results/RESULTS.md)
python eval/evaluate.py

# 4. Run the Adaption fine-tune (GPU) and score it on the same test set
python eval/run_model_predictions.py --base Qwen/Qwen3.5-4B --adapter ./best-checkpoint --out predictions.csv
python eval/score_predictions.py predictions.csv --name adaption

# 5. Classify an utterance
python -m router.router "mera order abhi tak deliver nahi hua"
```

## Results

All numbers come from `eval/evaluate.py` on the held-out test set (210 utterances, of which 60 are in the hard subset). The router was trained on 1,434 utterances. See `results/RESULTS.md` for the per-class report, confusion matrix and threshold sweep.

| System | Accuracy | Macro F1 | Hard-subset accuracy | Escalation rate | Accuracy on non-escalated |
|---|---|---|---|---|---|
| Baseline (Devanagari -> hindi, else english) | 50.0% | 0.394 | 50.0% | n/a | n/a |
| Baseline 2: script + keyword lists | 69.0% | 0.680 | 66.7% | n/a | n/a |
| Router (softmax regression, no threshold) | 94.3% | 0.943 | 88.3% | 0% | 94.3% |
| Router with escalation (tau = 0.80) | n/a | n/a | n/a | 9.0% | 97.4% |
| Base Qwen/Qwen3.5-4B, same prompt, no fine-tune | 66.2% | 0.673 | 58.3% | n/a | n/a |
| Adaption fine-tuned Qwen/Qwen3.5-4B (LoRA) | 99.5% | 0.995 | 98.3% | n/a | n/a |

What the numbers say:

- At tau = 0.80 the router escalates 9.0% of test utterances and is right on 97.4% of the rest. It made 12 errors in total: 7 were escalated and 5 still reached the fast path with high confidence.
- The weak spot is Hinglish written fully in Devanagari, where English words are transliterated (for example "इंटरव्यू"). Accuracy on Devanagari items is 87.2%, against 96.7% on Latin-script items.
- Speed: about 0.1 ms per utterance in pure Python on the build machine, measured on the test set.

- The Adaption fine-tune got 209 of 210 test items right. Per-class recall: english 100% (70/70), hindi 100% (70/70), hinglish 98.6% (69/70); the one miss was a Hinglish item labelled hindi. It gave no invalid replies.
- The same base model without the fine-tune scored 66.2%: it called 29 English and 27 Hindi items Hinglish. So the gain comes from the fine-tune, not the prompt.
- The router is still the cheap first stage (about 0.1 ms per utterance, no GPU). The fine-tuned model is the escalation path for the 9.0% the router is unsure about.
- These are held-out results on synthetic data written the same way as the training set, so real ASR transcripts will score lower. Training-side numbers that Adaption reports (win rate, validation loss) are separate and are not test accuracy.

## Dataset

- **Source.** Synthetic utterances written with AI assistance from a written label spec (`spec/LABEL_SPEC.md`). There are no real speech transcripts in this version.
- **Coverage.** 17 domains: banking/UPI, food delivery, rides, train/flight, telecom, health, shopping, weather, small talk, education, government services, home services, entertainment, complaints, reminders, agriculture, jobs.
- **Scripts.** Latin, Devanagari and mixed script, plus ASR-style lowercase variants without punctuation.
- **Cleaning.** Normalized, deduplicated, balanced across the three labels, split into train and test, with a leakage check that no test utterance appears in train.
- **Test set.** Written separately from the training data and never edited to raise scores.
- **Files.**
  - `data/train.jsonl`, `data/test.jsonl`: router training and test data.
  - `data/adaption/adaption_train.csv`, `adaption_train.jsonl`, `adaption_test.csv`, `adaption_test.jsonl`: prompt and completion columns for upload to Adaption.

Adaption prompt format:

```
prompt:     Classify the language of this utterance as hindi, english or hinglish. Reply with one word.
            Utterance: <text>
completion: <label>
```

## Repo layout

```
README.md
router/
  features.py        char n-gram, word and script features
  model.py           softmax (multinomial logistic) regression
  router.py          Router class + CLI: python -m router.router "text"
scripts/
  build_dataset.py   merge, clean, dedupe, balance, split, leakage check, export
  train.py           trains the router, writes models/router.json
eval/
  evaluate.py        baseline vs router, per-class report, confusion matrix,
                     threshold sweep; writes results/metrics.json, results/RESULTS.md
data/
  train.jsonl, test.jsonl
  adaption/          adaption_train.csv/.jsonl, adaption_test.csv/.jsonl
models/router.json   trained router weights
spec/LABEL_SPEC.md   label definitions and edge cases
docs/MODEL_CARD.md   model card for the Adaption fine-tune
docs/SUBMISSION_TEXTS.md
```

## Reproducibility

- No third-party packages; Python 3.9+ standard library only.
- Fixed random seeds in dataset building and training.
- `scripts/build_dataset.py` -> `scripts/train.py` -> `eval/evaluate.py` regenerates every number in the results table.
- `results/metrics.json` is the source of truth for reported metrics.

## Limitations

- The data is synthetic. There are no real speech transcripts yet, so real ASR noise (misrecognitions, filler words, accents) is only approximated.
- The test set is also synthetic, so real-world accuracy will be lower than the numbers above.
- The boundary between "Hindi with a few loanwords" and "Hinglish" is a judgement call. The label spec documents the rule used, but other annotators could reasonably disagree.
- Three labels only. Other Indian languages and other code-mixed pairs (for example Tanglish or Benglish) are out of scope.
- The confidence threshold tau was chosen on this data and should be re-tuned on real traffic.

## AI-assistance disclosure

The dataset utterances were written with AI assistance from a written label spec, then cleaned and checked by script. AI tools also helped draft code and documentation. All reported metrics come from running `eval/evaluate.py` on the held-out test set; none are estimated or hand-entered.

## License

MIT

## Links

- GitHub: {{GITHUB_LINK}}
- Hugging Face model: {{HF_LINK}}
- Kaggle: {{KAGGLE_LINK}}
- LinkedIn post: {{LINKEDIN_LINK}}
- X post: {{X_LINK}}
