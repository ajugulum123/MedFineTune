# RUNBOOK: Fine-tune Qwen2.5-7B on Lambda GPU

Train a medical-knowledge LoRA on a rented GPU, save it, then free the GPU.
End-to-end this is **~30-60 min of GPU time (a few dollars)**.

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
Get a Hugging Face token with the **Write** role: https://huggingface.co/settings/tokens
A Read token will crash training at startup with
`403 Forbidden: You don't have the rights to create a model under the namespace ...`.

---

## 1. Launch the instance (Lambda Cloud)
- Console, **Instances**, **Launch**, **1x A10 (24 GB)**: enough for QLoRA 7B, cheapest.
  - If A10 is unavailable, take **1x A100 40GB** (add `--no-4bit` for full-precision LoRA if you like).
- Attach your SSH key. Note the instance IP.
- **On-demand disk is wiped on terminate.** Push the adapter to HF (step 5) before you terminate.

## 2. Get code + data onto the box
Either clone the repo directly on the instance (see `GPU_PLAYBOOK.md`, the
usual path) or copy from your laptop:
```bash
IP=<instance-ip>
scp -r scripts requirements-train.txt DataMed/training ubuntu@$IP:~/med/
ssh ubuntu@$IP
```

## 3. Install deps (on the instance)
```bash
cd ~/MedFineTune
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
nvidia-smi          # confirm the GPU is visible and idle
```
Then apply the stock-image environment fixes in `GPU_PLAYBOOK.md` section 4
(torchvision pin, tf-keras, numpy<2 rebuild, jinja2>=3.1.0) before training.

## 4. Log in to HF + train
```bash
huggingface-cli login          # paste your Write token
huggingface-cli whoami         # must print the username used in --hub-model-id
USE_TF=0 USE_FLAX=0 nohup python3 scripts/train_sft.py \
    --hub-model-id <your-username>/qwen2.5-7b-med-assistant \
    --push \
    > train.log 2>&1 &
tail -f train.log              # Ctrl+C stops watching, not training
```
- Uses `max_length=2048`, QLoRA (4-bit), effective batch 16, 3 epochs.
- Watch the `eval_loss` at each epoch. If val loss turns **up** while train loss keeps dropping, you are overfitting; stop early or drop to 2 epochs (`--epochs 2`).
- If a run crashes, run `nvidia-smi` and kill any leftover python process before
  relaunching. A stale process holding VRAM is enough to OOM the next run at the
  evaluation step.
- Useful knobs: `--epochs`, `--lr`, `--lora-r`, `--batch-size`, `--grad-accum`, `--no-4bit`.

## 5. Verify the adapter landed
```bash
tail -20 train.log                        # expect final metrics + "Adapter saved to ..." + "Pushed adapter to ..."
ls -la DataMed/training/adapter/          # adapter_model.safetensors + adapter_config.json
```
`--push` already uploaded it to the Hub. Then:
- **Make the HF model repo private.** The trainer creates it with default
  (public) visibility: repo page, Settings, change visibility to Private.
- The `checkpoint-*` folders inside `adapter/` are mid-training snapshots for
  resuming; the top-level files are the final adapter. Nothing else on the box
  needs saving.

## 6. Quick inference sanity check (on the instance, before terminating)
Paste this whole block into the instance terminal. Replace the question with
one your training data actually covers and compare the answer against base
Qwen on a few examples:
```bash
cd ~/MedFineTune
python3 - <<'EOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "DataMed/training/adapter")
tok = AutoTokenizer.from_pretrained("DataMed/training/adapter")

msgs = [{"role": "user", "content": "Describe methotrexate: use, MOA, side effects."}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(inputs, max_new_tokens=300)
print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
EOF
```
First run takes a few minutes (loads the full 7B base in bf16). The pad-token /
attention-mask warning is harmless for single-prompt generation.

Then: Console, **Terminate** the instance. (Billing stops only when terminated.)

## 7. Deploy (separate, ongoing cost; pick one)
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
- **API / higher throughput:** serve the merged model with **vLLM** on a small GPU instance, or a serverless inference provider. This runs 24/7. Only do it if you need an always-on endpoint.

---

## Cost & time cheat-sheet
| Step | Time | Cost |
|---|---|---|
| Train (A10, QLoRA, 3 epochs) | ~20-45 min | ~$0.30-0.60 |
| Whole session incl. setup | <1.5 hr | ~$1-2 |
| Deployment (if always-on GPU) | ongoing | $/hr x 24 x 30 |

**Golden rule:** rent -> train -> push adapter -> terminate. Never leave a GPU idling.
