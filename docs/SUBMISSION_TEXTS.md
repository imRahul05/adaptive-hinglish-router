# Submission texts (drafts, nothing posted or submitted)

Router numbers below are real, from `eval/evaluate.py` on the 210-item held-out test set.
Adaption model numbers are real, from `eval/score_predictions.py` on the same 210 items (Kaggle T4 run).
Placeholders in {{double braces}} still need real links.

## LinkedIn post

I built an Adaptive Hinglish Router for the Anvita x Adaption challenge on HackCulture.

The problem came from Vaani, my speech-to-text app. People in India mix Hindi and English in one sentence: "mera UPI payment fail ho gaya, refund kab aayega?" Send that to an English-only or Hindi-only pipeline and the transcript breaks. Send everything to a large model and you pay for easy cases too.

The router labels each utterance as Hindi, English or Hinglish with a confidence score. Confident cases go to a small, cheap path. Unsure cases escalate to a large model or ask the user to repeat, and corrections feed the next dataset.

What I built:
1. A 1,434-utterance labelled dataset across 17 everyday domains, in Latin, Devanagari and mixed script
2. A dependency-free Python router (character n-grams, word and script features, softmax regression)
3. Qwen/Qwen3.5-4B fine-tuned on Adaption with AutoScientist (LoRA), as the escalation path for unsure cases

Results on a held-out test set of 210 utterances: the "Devanagari means Hindi" rule scored 50.0%, a keyword rule 69.0%, and the router 94.3%. At its confidence threshold it escalates 9.0% of utterances and is right on 97.4% of the rest. The Adaption fine-tune scored 99.5% (209 of 210), up from 66.2% for the same base model without fine-tuning.

The data is synthetic, written with AI assistance, so real-world accuracy will be lower. For the router, Hinglish written in Devanagari is still the weak spot.

Code: {{GITHUB_LINK}}
Model: {{HF_LINK}}
Kaggle: {{KAGGLE_LINK}}

#Hinglish #SpeechToText #NLP #MachineLearning #Anvita #Adaption #HackCulture

## X post

Built an Adaptive Hinglish Router for #Anvita x #Adaption: it labels speech-to-text as Hindi, English or Hinglish and sends unsure cases to a fine-tuned Qwen3.5-4B. On 210 held-out items: script rule 50.0%, router 94.3%, fine-tune 99.5%. {{GITHUB_LINK}} #Hinglish #NLP

## HackCulture form fields

**Theme:** Build, Customize & Release Your Model

**Title:** Adaptive Hinglish Router for Speech-to-Text

**Idea:**
Voice apps in India get a lot of code-mixed speech like "mera order abhi tak deliver nahi hua". If a Hinglish utterance goes to an English-only or Hindi-only pipeline, the transcript and intent break; if everything goes to a large model, compute is wasted on easy cases. The Adaptive Hinglish Router labels each speech-to-text utterance as Hindi, English or Hinglish with a confidence score. Confident cases go to a small language-specific path; low-confidence cases escalate to a large model or ask the user to repeat, and corrections feed dataset v2 and retraining. The entry has three parts: an original 1,434-utterance labelled dataset across 17 domains in Latin, Devanagari and mixed script; a dependency-free Python router that scores 94.3% on a 210-item held-out test set against 50.0% for the common "Devanagari means Hindi" rule and 69.0% for a keyword rule; and Qwen/Qwen3.5-4B fine-tuned on Adaption with AutoScientist (LoRA), which scores 99.5% on the same test set against 66.2% for the base model without fine-tuning, released on Hugging Face and Kaggle.

**LinkedIn link:** {{LINKEDIN_LINK}}

**Kaggle link:** {{KAGGLE_LINK}}

**HF link:** {{HF_LINK}}

**GitHub link (optional):** {{GITHUB_LINK}}

**X link (optional):** {{X_LINK}}

**Additional info (optional):**
All metrics come from eval/evaluate.py (router and baselines) and eval/score_predictions.py (Adaption model) on the same 210-item held-out test set, which was written separately from the training data and never edited to raise scores. The escalation threshold was chosen by cross-validation on training data only. The dataset is synthetic: utterances were written with AI assistance from a written label spec, then deduplicated, balanced and checked for test leakage. AI tools also helped write code and documentation. Real-world accuracy will be lower than reported. Adaption credits used: 15.
