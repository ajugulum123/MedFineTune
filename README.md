# MedFineTune

Fine-tune an open-weights LLM (Qwen2.5-7B-Instruct) into a **medical knowledge
assistant** from a corpus of medical-school study material: disease/drug tables,
practice exams, reference texts and physical-exam video transcripts.

The pipeline turns raw source files into a curated, chat-format SFT dataset and
trains a QLoRA adapter on a single GPU.

```
raw sources --parse--> structured + chat JSONL --prep--> train/val split --train--> LoRA adapter
 (DataMed/)            (DataMed/jsonl/)                 (DataMed/training/)         (HF Hub / GGUF)
```

> **Note:** the raw `DataMed/` source material (Netter Atlas, NBME exams,
> textbooks, videos) is copyrighted and is **not** committed. Neither is the
> curated training JSONL in `DataMed/training/`, which embeds verbatim source
> text: generate it locally and copy it to the training box with `scp` (see
> `RUNBOOK.md`). Keep the Hugging Face model repo private too: the trainer creates it with default (public) visibility on the first
> push, so switch it to private right after training.

## Pipeline

### 1. Parse: `scripts/parse_datamed.py`
Parses every non-mp4 type in `DataMed/` into JSONL under `DataMed/jsonl/`.
For each source it writes a `.records.jsonl` (canonical structured records) and a
`.chat.jsonl` (OpenAI/HF chat format), plus combined aggregates.

| Source | Handling |
|---|---|
| `.xlsx` disease/drug tables | one record per table row |
| `.docx` module exams | one record per question (extract-as-is; no fabricated answer) |
| `.docx` resource list | one record per resource link |
| NBME `.pdf` exams | one record per item; real `Correct Answer` + explanation captured when present |
| reference `.pdf` (Netter, Heme chart) | one passage record per page |
| transcript `.json` | one record per video |

Scanned image-only PDFs (no text layer) and the Flash `.zip` are skipped and
reported. Run: `python3 scripts/parse_datamed.py`

### 2. Prep: `scripts/prep_training.py`
Curates the parsed records into a training-ready set for a **knowledge assistant**:
keeps disease/drug facts, answered NBME items, exam explanations, transcripts;
drops answerless/weak-signal exams and (by default) Netter label passages;
deduplicates, filters by length and writes a stratified `train.jsonl` / `val.jsonl`
plus `stats.json`. Policy knobs: `--include-netter`, `--include-answerless`,
`--val-frac`, `--max-chars`. Run: `python3 scripts/prep_training.py`

### 3. Token report: `scripts/token_report.py`
Tokenizes the split with the target model's chat template and reports the
length distribution so you can set `max_length` and estimate cost.
Run: `python3 scripts/token_report.py` (default model Qwen2.5-7B-Instruct).
Current data: median ~142 tok, p99 ~1335, so `max_length=2048` truncates <1%.

### 4. Train: `scripts/train_sft.py`
QLoRA SFT of Qwen2.5-7B-Instruct (4-bit, fits a 24 GB GPU). Reads
`DataMed/training/{train,val}.jsonl`, saves a LoRA adapter and optionally pushes
to the HF Hub. See `RUNBOOK.md` for the workflow and `GPU_PLAYBOOK.md` for the
exact commands plus environment fixes on a stock Lambda image.
```bash
python3 scripts/train_sft.py --hub-model-id ajugulum123/qwen2.5-7b-med-assistant --push
```

### 5. Verify and wrap up
After training finishes on the GPU box:
1. Check the tail of `train.log` for the final eval metrics, `Adapter saved to ...`
   and `Pushed adapter to ...`.
2. Smoke test the adapter on the box before terminating (RUNBOOK.md step 6):
   ask questions covered by the training data and compare against base Qwen.
3. Make the HF model repo private (repo page, Settings, change visibility).
4. Terminate the instance. The adapter lives on the Hub; the mid-training
   `checkpoint-*` folders are only for resuming and can be discarded.

### 6. Run locally with Ollama (Mac, no GPU)

After training, merge the LoRA adapter into the base model and convert to GGUF on
the GPU box (see **RUNBOOK.md** step 7). Download `med.gguf` to your Mac **before**
you terminate the instance — on-demand disk is wiped on terminate. The file is
~4–8 GB depending on quant; it is gitignored (`*.gguf`).

**Install Ollama** (use the official installer if Homebrew fails on tap trust):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

On macOS, Ollama runs as a background app; you usually do not need a separate
`ollama serve` terminal.

**Put the model file in one folder**, e.g. `models/` at the repo root:

```bash
mkdir -p models
mv ~/Downloads/med.gguf models/
cd models
```

**Create a `Modelfile`** next to `med.gguf`:

```
FROM ./med.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}
{{ end }}<|im_start|>user
{{ .Prompt }}
<|im_start|>assistant
"""
PARAMETER stop ""
SYSTEM "You are a medical knowledge assistant trained on medical school study material."
```

Or create it from the shell:

```bash
cat > Modelfile <<'EOF'
FROM ./med.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}
{{ end }}<|im_start|>user
{{ .Prompt }}
<|im_start|>assistant
"""
PARAMETER stop ""
SYSTEM "You are a medical knowledge assistant trained on medical school study material."
EOF
```

**Register the model and chat:**

```bash
ollama create med-assistant -f Modelfile
ollama run med-assistant
```

Example prompts (topics covered by the training data):

- `Describe methotrexate: use, MOA, and side effects.`
- `What are the ABCDE criteria for assessing moles?`
- `Explain how to examine the cranial nerves.`

Exit the chat with `/bye` or `Ctrl+D`.

**Notes**

- First reply can take 30–60 seconds while the model loads into RAM.
- The Hugging Face repo page snippet (`AutoModel.from_pretrained(...)`) does **not**
  run chat inference; it loads weights only. Use Ollama or the Python snippet in
  **RUNBOOK.md** step 6 on a GPU.
- To rebuild after retraining: merge → convert → download a new `med.gguf`, then
  `ollama create med-assistant -f Modelfile` again (same name overwrites).

## Setup
```bash
pip install -r requirements.txt          # parsing (openpyxl, python-docx, PyMuPDF, ...)
pip install -r requirements-train.txt    # training (transformers, trl, peft, bitsandbytes, ...)
```
Parsing runs locally; training runs on a GPU (see **RUNBOOK.md** and
**GPU_PLAYBOOK.md**).

## Dataset at a glance
~2,485 curated chat examples (~834K Qwen tokens): disease/drug facts (largest
share), answered NBME items with reasoning, exam explanations and exam-video
narration. Regenerate anytime with steps 1-2.

## Layout
```
scripts/               parse / prep / token_report / train (+ transcribe, build_jsonl)
DataMed/training/      train.jsonl, val.jsonl, stats.json   (committed)
DataMed/               raw sources + jsonl/ intermediates    (gitignored)
requirements*.txt      parsing / training deps
RUNBOOK.md             step-by-step Lambda GPU training + merge to GGUF
GPU_PLAYBOOK.md        exact clone-to-train commands + stock-image fixes
models/                local folder for med.gguf + Modelfile (gitignored)
```
