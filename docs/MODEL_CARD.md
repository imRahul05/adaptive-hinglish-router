---
language:
  - hi
  - en
license: mit
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
tags:
  - hinglish
  - code-mixing
  - language-identification
  - routing
  - speech-to-text
  - lora
  - adaption
  - anvita
datasets:
  - {{HF_DATASET_ID}}
---

# Adaptive Hinglish Router (Adaption fine-tune of Qwen/Qwen3.5-4B)

> **Status:** trained on Adaption and scored on the 210-item held-out test set on a free Kaggle T4 GPU. All numbers below are measured. Training settings that AutoScientist chose and that are not in the exported files are marked "set by AutoScientist".

## Model details

- **Developed by:** Rahul Kumar ([imRahul05](https://github.com/imRahul05))
- **Model type:** small instruction model with a LoRA adapter, fine-tuned for three-way language classification
- **Base model:** Qwen/Qwen3.5-4B
- **Languages:** Hindi, English, and Hindi-English code-mixed (Hinglish), in Latin, Devanagari and mixed script
- **License:** MIT for the adapter and dataset; the base model keeps its own license
- **Built on:** [Adaption](https://adaptionlabs.ai) (Adaptive Data, AutoScientist SFT)
- **Context:** Anvita x Adaption challenge on HackCulture, theme "Build, Customize & Release Your Model"
- **Code:** {{GITHUB_LINK}}
- **Kaggle:** {{KAGGLE_LINK}}

The model reads one speech-to-text utterance and replies with one word: `hindi`, `english` or `hinglish`. It is the large-model counterpart of the dependency-free reference router in the GitHub repo, which uses char n-gram and word features with softmax regression and escalates low-confidence cases.

## Intended use

- Routing ASR transcripts in Indian voice products to the right downstream pipeline (Hindi, English, or code-mixed).
- Acting as the escalation path for utterances the small reference router is not confident about.
- Research and teaching on code-mixed language identification.

## Out-of-scope use

- Languages other than Hindi and English, or other code-mixed pairs (Tamil-English, Bengali-English and so on).
- Judging a person's identity, origin, education or ability from how they speak.
- Translation, transcription or any generation task beyond the one-word label.
- High-stakes decisions without a human or fallback path, since the model was trained and tested only on synthetic text.

## Training data

- Synthetic utterances written with AI assistance from a written label spec (`spec/LABEL_SPEC.md` in the repo).
- 17 domains: banking/UPI, food delivery, rides, train/flight, telecom, health, shopping, weather, small talk, education, government services, home services, entertainment, complaints, reminders, agriculture, jobs.
- Latin, Devanagari and mixed script, plus ASR-style lowercase variants.
- Deduplicated, balanced across the three labels, with a leakage check between train and test.
- Training set size: 1,434. Held-out test set size: 210 (hard subset: 60).
- Format: prompt and completion columns (`data/adaption/adaption_train.csv` / `.jsonl`).
- The held-out test set was written separately and never edited to raise scores.

## Training procedure

1. **Adaptive Data** on Adaption. An audit found it had changed 142 of the 1,434 labels, mostly by script alone, so every label was restored to the original before training.
2. **AutoScientist SFT** with LoRA on Qwen/Qwen3.5-4B, on the 1,434 rows with original labels.

Training settings:

| Setting | Value |
|---|---|
| Method | SFT with LoRA (AutoScientist) |
| LoRA rank | 32 (from `adapter_config.json`) |
| Target modules | q, k, v, o, gate, up, down projections; vision tower excluded |
| Learning rate, batch size, epochs | set by AutoScientist |
| Adaption credits used | 15 |

Adaption's own training-side report (win rate 55 vs 45, validation loss 0.007) is not test accuracy and is kept separate from the table below.

## Evaluation

Evaluated on the held-out synthetic test set (210 utterances), using exact match on the one-word reply after lowercasing and trimming.

| System | Accuracy | Macro F1 | Hard-subset accuracy |
|---|---|---|---|
| Baseline (Devanagari -> hindi, else english) | 50.0% | 0.394 | 50.0% |
| Baseline 2: script + keyword lists | 69.0% | 0.680 | 66.7% |
| Reference router (softmax regression) | 94.3% | 0.943 | 88.3% |
| Reference router with escalation (tau = 0.80) | 97.4% on non-escalated, 9.0% escalated | n/a | n/a |
| Base Qwen/Qwen3.5-4B, no fine-tune | 66.2% | 0.673 | 58.3% |
| This model (Qwen/Qwen3.5-4B + LoRA) | 99.5% | 0.995 | 98.3% |

Baseline and reference router numbers come from `eval/evaluate.py`. The two Qwen rows come from `eval/score_predictions.py` on the model's replies, run in `eval/kaggle_score_adaption_model.ipynb` on a Kaggle T4.

Per-class results for this model: english recall 100% (70/70), hindi 100% (70/70), hinglish 98.6% (69/70). Precision: english 1.000, hindi 0.986, hinglish 1.000. It gave 0 invalid replies. The base model without the fine-tune labelled 29 English and 27 Hindi items as Hinglish.

The test set is synthetic, written the same way as the training data, so expect lower accuracy on real ASR transcripts.

## Limitations and bias

- **Synthetic data only.** No real speech transcripts were used, so real ASR noise, accents and filler words are only approximated.
- **Synthetic test set.** The test set is also synthetic, so real-world accuracy will be lower than reported.
- **Label boundary.** Whether "Hindi with some English loanwords" counts as Hindi or Hinglish is a judgement call. The label spec documents the rule used, and other annotators could disagree.
- **Regional and social variation.** The data reflects the phrasing in the spec and the AI-assisted writing process, and may under-represent some regions, dialects and registers.
- **Output format.** A generative model can occasionally reply with something other than the three labels; downstream code should treat any other output as "escalate".

## How to use

Prompt format (same as training):

```
Classify the language of this utterance as hindi, english or hinglish. Reply with one word.
Utterance: <text>
```

Expected completion: `hindi`, `english` or `hinglish`.

Example with `transformers` and `peft`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "{{HF_LINK}}"  # replace with the Hugging Face repo id

tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id)
model = PeftModel.from_pretrained(model, adapter_id)

text = "mera order abhi tak deliver nahi hua"
prompt = (
    "Classify the language of this utterance as hindi, english or hinglish. "
    "Reply with one word.\nUtterance: " + text
)
messages = [{"role": "user", "content": prompt}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
out = model.generate(inputs, max_new_tokens=4)
label = tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True).strip().lower()
if label not in {"hindi", "english", "hinglish"}:
    label = "escalate"
print(label)
```

## Citation

```bibtex
@misc{kumar2026adaptivehinglishrouter,
  title        = {Adaptive Hinglish Router: confidence-based routing of Hindi, English and Hinglish speech-to-text utterances},
  author       = {Kumar, Rahul},
  year         = {2026},
  howpublished = {\url{ {{GITHUB_LINK}} }},
  note         = {Anvita x Adaption challenge, HackCulture}
}
```

## Disclosure

The training and test utterances were written with AI assistance from a written label spec, then cleaned, deduplicated and checked by script. AI tools also helped draft code and documentation. No metric on this card is estimated or hand-entered: reference router metrics come from `eval/evaluate.py` on the held-out test set, and the fine-tuned model's metrics will be added only after it has been evaluated on the same set.
