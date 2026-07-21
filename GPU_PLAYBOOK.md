# GPU Playbook — Clone → Train (MedFineTune)

Step-by-step to go from a fresh rented GPU box (Lambda / JupyterLab terminal) to a
running QLoRA fine-tune of Qwen2.5-7B on the curated medical data in this repo.

This captures the **exact commands** plus the **environment fixes** needed on a
stock Lambda image (mismatched preinstalled packages are common there).

> **Golden rule:** rent → train → push adapter to HF → **terminate the instance**.
> Billing stops only when the instance is terminated.

---

## 0. Prerequisites

- A GitHub token or SSH key that can read `ajugulum123/MedFineTune` (private repo).
- A Hugging Face token with **Write** scope: https://huggingface.co/settings/tokens
- A GPU with ≥24 GB VRAM (A10 works; A100 40GB is better).

---

## 1. Clone the repo

**Option A — HTTPS with a Personal Access Token (simplest on a web terminal):**

Create a token (fine-grained: **Contents: Read**, or classic: **`repo`** scope), then:

```bash
git clone https://YOUR_TOKEN@github.com/ajugulum123/MedFineTune.git
cd MedFineTune
```

**Option B — SSH key:**

Get the private key onto the box (paste into `~/.ssh/id_ed25519_ajugulum123`,
since `scp` may not reach a web-terminal box), then:

```bash
chmod 600 ~/.ssh/id_ed25519_ajugulum123
GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_ajugulum123 -o IdentitiesOnly=yes" \
  git clone git@github.com:ajugulum123/MedFineTune.git
cd MedFineTune
```

> Password auth over HTTPS no longer works on GitHub — you must use a token or SSH key.

---

## 2. Confirm the data and GPU

```bash
cd ~/MedFineTune
ls DataMed/training/      # expect: train.jsonl  val.jsonl  stats.json
nvidia-smi                # confirm the GPU is visible and idle
```

The large raw videos/PDFs are intentionally **not** in the repo (gitignored). Only
the curated `train.jsonl` / `val.jsonl` are needed to train.

---

## 3. Install dependencies

Install PyTorch first (matched to CUDA 12.1), then the training stack:

```bash
cd ~/MedFineTune
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
```

---

## 4. Fix the stock-image environment (do this BEFORE training)

A fresh Lambda image often ships packages that conflict with the pinned training
stack. Apply these three fixes up front to avoid the import errors below.

```bash
# (a) torchvision must match torch 2.5.1 — otherwise: "operator torchvision::nms does not exist"
pip install "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121

# (b) Transformers 4.46.x needs the legacy Keras shim — otherwise: "Keras 3 ... not yet supported"
pip install tf-keras

# (c) Pin NumPy < 2 and rebuild NumPy-linked packages —
#     otherwise: "numpy.dtype size changed ... binary incompatibility"
pip install "numpy<2.0" --force-reinstall
pip install --force-reinstall pandas pyarrow datasets

# (d) Upgrade jinja2 past Ubuntu's system 3.0.3 —
#     otherwise: "apply_chat_template requires jinja2>=3.1.0"
pip install --user --upgrade "jinja2>=3.1.0"
```

**Verify the whole chain imports cleanly:**

```bash
python3 -c "import torch, torchvision, numpy, pandas; \
from trl import SFTConfig, SFTTrainer; \
print('imports OK | torch', torch.__version__, '| tv', torchvision.__version__, \
'| numpy', numpy.__version__, '| cuda', torch.cuda.is_available())"
```

You want: no traceback, `torch 2.5.1`, `tv 0.20.1`, `numpy 1.x`, `cuda True`.

### Troubleshooting quick-reference

| Error in `train.log` | Cause | Fix |
|---|---|---|
| `operator torchvision::nms does not exist` | torchvision ≠ torch version | `pip install "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121` |
| `Keras 3 ... not yet supported ... install tf-keras` | Keras 3 preinstalled | `pip install tf-keras` |
| `numpy.dtype size changed ... binary incompatibility` | NumPy 2 vs packages built for NumPy 1 | `pip install "numpy<2.0" --force-reinstall` then rebuild `pandas pyarrow datasets` |
| `apply_chat_template requires jinja2>=3.1.0` | Ubuntu system jinja2 is 3.0.3 | `pip install --user --upgrade "jinja2>=3.1.0"` |

---

## 5. Log in to Hugging Face

```bash
huggingface-cli login      # paste your WRITE-scope token
```

Make sure the model repo `ajugulum123/qwen2.5-7b-med-assistant` exists on HF, or
that your token is allowed to auto-create it on push.

---

## 6. Start training (resilient to disconnects)

Run under `nohup` so it survives the browser tab closing:

```bash
cd ~/MedFineTune
nohup python3 scripts/train_sft.py \
  --hub-model-id ajugulum123/qwen2.5-7b-med-assistant \
  --push \
  > train.log 2>&1 &
```

Monitor it:

```bash
tail -f train.log          # Ctrl+C stops watching, NOT training
ps -p <PID>                # PID printed as "[1] <PID>" when you launched
nvidia-smi                 # should show python using GPU memory + non-zero GPU-Util
```

Defaults: `max_length=2048`, QLoRA (4-bit), effective batch 16, 3 epochs.
Useful knobs: `--epochs`, `--lr`, `--lora-r`, `--batch-size`, `--grad-accum`, `--no-4bit`.
Watch `eval_loss` per epoch — if it rises while train loss falls, you're overfitting
(drop to `--epochs 2`).

Expected wall-clock: **~15–45 min** depending on GPU (A100 faster than A10).

---

## 7. Verify, then FREE the GPU

```bash
ls -la DataMed/training/adapter/    # adapter_model.safetensors + adapter_config.json
```

`--push` already uploaded the adapter to the Hub — confirm it at
https://huggingface.co/ajugulum123/qwen2.5-7b-med-assistant

Then **terminate the instance** in the Lambda console. On-demand disk is wiped on
terminate, so make sure the push succeeded first.

---

## TL;DR (all commands, happy path)

```bash
# clone
git clone https://YOUR_TOKEN@github.com/ajugulum123/MedFineTune.git
cd MedFineTune

# confirm
ls DataMed/training/ && nvidia-smi

# install
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt

# env fixes
pip install "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121
pip install tf-keras
pip install "numpy<2.0" --force-reinstall
pip install --force-reinstall pandas pyarrow datasets
pip install --user --upgrade "jinja2>=3.1.0"

# hf login
huggingface-cli login

# train
nohup python3 scripts/train_sft.py \
  --hub-model-id ajugulum123/qwen2.5-7b-med-assistant --push > train.log 2>&1 &
tail -f train.log
```
