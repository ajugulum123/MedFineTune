# RUNBOOK — Fine-tune Qwen2.5-7B on Lambda GPU

Train a medical-knowledge LoRA on a rented GPU, save it, then free the GPU.
End-to-end this is **~30–60 min of GPU time (a few dollars)**.

Pipeline recap (run locally first, commit the outputs):
```
DataMed/  --parse_datamed.py-->  jsonl/  --prep_training.py-->  training/{train,val}.jsonl
```
Only `DataMed/training/` + `scripts/` + `requirements-train.txt` need to go to the GPU.

---

## 0. Before you rent anything (local)
```bash
python3 scripts/parse_datamed.py      # DataMed/ -> DataMed/jsonl/
python3 scripts/prep_training.py      # -> DataMed/training/train.jsonl, val.jsonl
python3 scripts/token_report.py       # sanity: max_length 2048 is fine (p99 ~1335)
```
Get a Hugging Face token with **write** scope: https://huggingface.co/settings/tokens

---

## 1. Launch the instance (Lambda Cloud)
- Console → **Instances → Launch** → **1× A10 (24 GB)** — enough for QLoRA 7B, cheapest.
  - If A10 is unavailable, take **1× A100 40GB** (add `--no-4bit` for full-precision LoRA if you like).
- Attach your SSH key. Note the instance IP.
- ⚠️ **On-demand disk is wiped on terminate.** Push the adapter to HF (step 5) before you terminate.

## 2. Copy code + data up
From your laptop:
```bash
IP=<instance-ip>
scp -r scripts requirements-train.txt DataMed/training ubuntu@$IP:~/med/
ssh ubuntu@$IP
```

## 3. Install deps (on the instance)
```bash
cd ~/med
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
nvidia-smi          # confirm the GPU is visible
```

## 4. Log in to HF + train
```bash
huggingface-cli login          # paste your write token
python3 scripts/train_sft.py \
    --hub-model-id <your-username>/qwen2.5-7b-med-assistant \
    --push
```
- Uses `max_length=2048`, QLoRA (4-bit), effective batch 16, 3 epochs.
- Watch the `eval_loss` at each epoch — if val loss turns **up** while train loss keeps dropping, you're overfitting; stop early or drop to 2 epochs (`--epochs 2`).
- Useful knobs: `--epochs`, `--lr`, `--lora-r`, `--batch-size`, `--grad-accum`, `--no-4bit`.

## 5. Verify the adapter landed, then FREE the GPU
```bash
ls -la DataMed/training/adapter/          # adapter_model.safetensors + adapter_config.json
```
`--push` already uploaded it to the Hub. Confirm the repo exists, then:
- Console → **Terminate** the instance. (Billing stops only when terminated.)

---

## 6. Quick inference sanity check (anywhere with a GPU, or the same instance before terminating)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(base)
m = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
m = PeftModel.from_pretrained(m, "<your-username>/qwen2.5-7b-med-assistant")
msgs = [{"role":"user","content":"Describe methotrexate: use, MOA, side effects."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(m.device)
print(tok.decode(m.generate(ids, max_new_tokens=256)[0][ids.shape[1]:], skip_special_tokens=True))
```

## 7. Deploy (separate, ongoing cost — pick one)
- **Local / cheapest:** merge the adapter, convert to GGUF, run with Ollama/llama.cpp (even CPU):
  ```bash
  # merge
  python3 -c "from peft import AutoPeftModelForCausalLM as M; \
    m=M.from_pretrained('DataMed/training/adapter'); \
    m.merge_and_unload().save_pretrained('merged'); \
    __import__('transformers').AutoTokenizer.from_pretrained('DataMed/training/adapter').save_pretrained('merged')"
  # convert (in a llama.cpp checkout)
  python3 llama.cpp/convert_hf_to_gguf.py merged --outfile med.gguf --outtype q4_k_m
  ```
- **API / higher throughput:** serve the merged model with **vLLM** on a small GPU instance, or a serverless inference provider. This runs 24/7 — only do it if you need an always-on endpoint.

---

## Cost & time cheat-sheet
| Step | Time | Cost |
|---|---|---|
| Train (A10, QLoRA, 3 epochs) | ~20–45 min | ~$0.30–0.60 |
| Whole session incl. setup | <1.5 hr | ~$1–2 |
| Deployment (if always-on GPU) | ongoing | $/hr × 24 × 30 |

**Golden rule:** rent → train → push adapter → terminate. Never leave a GPU idling.
