# Adaption steps (each spend waits for Rahul's yes)

Files to upload: `data/adaption/adaption_train.csv` (1,434 rows, columns prompt, completion).
Keep `data/adaption/adaption_test.csv` (210 rows) for evaluation only: do NOT upload it as training
data and do NOT run Expand/Improve on it, or the test set stops being held out.

1. Upload adaption_train.csv as a new dataset. (Upload: needs approval.)
2. Adaptive Data: improve/expand the training set. Read the credit estimate, stop, approve.
3. Visualize: screenshot label balance and domain coverage for the README.
4. AutoScientist SFT: pick a small base (Qwen3 4B Instruct, Gemma 3 4B IT or Llama 3.2 3B),
   LoRA rank 16, alpha 32, lr 2e-4, batch 8, epochs 3. Read the credit estimate, stop, approve.
5. Download best-checkpoint.tgz (a LoRA adapter for Qwen/Qwen3.5-4B) and extract it. On a free GPU
   notebook (Kaggle or Colab), run the base model and the adapted model on the same 210 test prompts:
   pip install torch transformers peft accelerate
   python eval/run_model_predictions.py --base Qwen/Qwen3.5-4B --out results/pred_base.csv
   python eval/run_model_predictions.py --base Qwen/Qwen3.5-4B --adapter ./best-checkpoint --out results/pred_adapted.csv
   python eval/score_predictions.py results/pred_base.csv --name qwen_base
   python eval/score_predictions.py results/pred_adapted.csv --name qwen_adapted
   Put those numbers (not the platform's own training metrics) in the README, model card and posts.
   The base vs adapted pair is the "baseline vs your model" comparison the judges ask for.
6. Download the checkpoint .tgz and upload to Hugging Face and Kaggle with docs/MODEL_CARD.md.
