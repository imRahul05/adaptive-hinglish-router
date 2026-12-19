"""Run a Hugging Face model (optionally with a LoRA adapter) on the held-out test prompts.

Writes a predictions CSV that eval/score_predictions.py scores. Needs a GPU machine
(for example a free Kaggle or Colab notebook) and:  pip install torch transformers peft accelerate

Base model only (zero-shot baseline):
  python eval/run_model_predictions.py --base Qwen/Qwen3.5-4B --out results/pred_base.csv
Base + the AutoScientist LoRA checkpoint (extract best-checkpoint.tgz first):
  python eval/run_model_predictions.py --base Qwen/Qwen3.5-4B --adapter ./best-checkpoint --out results/pred_adapted.csv
Then:
  python eval/score_predictions.py results/pred_base.csv --name qwen_base
  python eval/score_predictions.py results/pred_adapted.csv --name qwen_adapted
"""
import argparse
import csv
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model id or path, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", default=None, help="folder with adapter_config.json / adapter_model.safetensors")
    ap.add_argument("--test", default=os.path.join(ROOT, "data", "adaption", "adaption_test.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-chat-template", action="store_true",
                    help="feed the raw prompt instead of the tokenizer's chat template")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = a.base  # the adapter folder points at a private base repo, so load the tokenizer from --base
    tok = AutoTokenizer.from_pretrained(tok_src)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    try:  # Qwen3.5 checkpoints are image-text-to-text models; Adaption trained the LoRA on that wrapper
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.base, torch_dtype=dtype, device_map="auto")
    except Exception as e:
        print("ImageTextToText load failed, using CausalLM:", e)
        model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        print("lora modules loaded:", sum(1 for n, _ in model.named_modules() if n.endswith("lora_A")))
    model.eval()

    with open(a.test, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]

    def render(prompt):
        if a.no_chat_template or not getattr(tok, "chat_template", None):
            return prompt
        msgs = [{"role": "user", "content": prompt}]
        try:  # Qwen3-style models: turn off thinking so the reply is just the label
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    preds = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        enc = tok([render(r["prompt"]) for r in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
            preds.append({"prompt": r["prompt"], "prediction": tok.decode(seq, skip_special_tokens=True).strip()})
        print("%d/%d" % (len(preds), len(rows)))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["prompt", "prediction"], quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(preds)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
