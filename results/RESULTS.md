# Results on the held-out test set

Test set: 210 utterances (70 per label, 60 marked hard). Never used for training or for choosing tau.

| System | Accuracy | Macro F1 | Accuracy on hard items |
|---|---|---|---|
| Baseline: script rule (Devanagari = Hindi, else English) | 50.0% | 0.394 | 50.0% |
| Baseline: script + keyword lists | 69.0% | 0.680 | 66.7% |
| Adaptive Hinglish Router (no escalation) | 94.3% | 0.943 | 88.3% |

## Escalation at tau = 0.80 (chosen by cross-validation on training data)

- Escalated to the large path: 9.0% of utterances
- Accuracy on the utterances kept on the fast path: 97.4%
- Router errors: 12, of which 7 were escalated and 5 reached the fast path

## Router confusion matrix (rows = gold, columns = predicted)

| | english | hindi | hinglish |
|---|---|---|---|
| english | 70 | 0 | 0 |
| hindi | 0 | 68 | 2 |
| hinglish | 0 | 10 | 60 |

## Router accuracy by script

- devanagari: 87.2% (n=47)
- latin: 96.7% (n=150)
- mixed: 92.3% (n=13)

## Adaption fine-tune (Qwen/Qwen3.5-4B + LoRA), same 210-item held-out test

Scored with `eval/score_predictions.py` in `eval/kaggle_score_adaption_model.ipynb` on a Kaggle T4 GPU. Full numbers are in `metrics_qwen_base.json` and `metrics_qwen_adapted.json`.

| System | Accuracy | Macro F1 | Hard subset | english recall | hindi recall | hinglish recall | Invalid replies |
|---|---|---|---|---|---|---|---|
| Base Qwen/Qwen3.5-4B, no fine-tune | 66.2% | 0.673 | 58.3% | 58.6% | 61.4% | 78.6% | 0 |
| Adaption fine-tune (LoRA rank 32, 128 LoRA modules loaded) | 99.5% | 0.995 | 98.3% | 100% | 100% | 98.6% | 0 |

Adaption's training-side numbers (win rate 55 vs 45, validation loss 0.007) are not test accuracy and are reported separately.
