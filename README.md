# Answer Sheet Evaluation — Qwen2.5-3B-Instruct QLoRA Fine-Tuning

Production-grade system for automated answer sheet evaluation using **Qwen2.5-3B-Instruct** fine-tuned with **QLoRA** (LoRA + 4-bit quantization).

## Architecture

```
Raw JSON → Validation → Preprocessing → Chat Template → Tokenization
     → Dynamic Padding → Custom Collator → Batching → Training
```

**Inference**: Load base model in 4-bit → Apply trained LoRA adapter → Generate structured evaluation JSON.

## Project Structure

```
AIq/
├── configs/                    # All hyperparameters & settings
│   ├── model_config.py         # Model ID, 4-bit quantization config
│   ├── lora_config.py          # LoRA rank, alpha, target modules
│   └── training_config.py      # Epochs, batch size, scheduler
├── data/                       # Data pipeline
│   ├── raw/                    # Raw JSON dataset
│   ├── processed/              # Cached tokenized data
│   ├── schema.py               # Pydantic validation schemas
│   ├── dataset_loader.py       # Load + validate + split
│   ├── preprocessor.py         # → Chat template formatting
│   └── tokenizer_utils.py      # Tokenization + dynamic padding collator
├── model/                      # Model management
│   ├── loader.py               # Load 4-bit base + LoRA (train & inference)
│   └── merge.py                # Optional: merge LoRA into base model
├── training/                   # Training loop
│   └── trainer.py              # SFTTrainer + callbacks
├── inference/                  # Production inference
│   └── evaluator.py            # Load model + evaluate answers
├── scripts/                    # CLI entrypoints
│   ├── download_model.py       # Download Qwen2.5-3B-Instruct
│   ├── train.py                # Main training script
│   ├── infer.py                # Main inference script
│   └── validate_data.py        # Validate dataset before training
├── outputs/                    # Generated outputs
│   ├── checkpoints/            # LoRA adapter checkpoints
│   └── logs/                   # TensorBoard logs
├── requirements.txt
├── setup.py
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the model

```bash
python scripts/download_model.py
```

### 3. Validate your dataset

```bash
python scripts/validate_data.py --data-path data/raw/answer_sheet_evaluation_dataset_20.json --verbose
```

### 4. Train

```bash
python scripts/train.py \
    --data-path data/raw/answer_sheet_evaluation_dataset_20.json \
    --epochs 10 \
    --batch-size 2 \
    --lr 2e-4
```

### 5. Run inference

```bash
# Interactive mode
python scripts/infer.py --adapter-path outputs/checkpoints/final --interactive

# Batch mode
python scripts/infer.py --adapter-path outputs/checkpoints/final \
    --input-file data/raw/test.json --output-file results.json

# Single evaluation
python scripts/infer.py --adapter-path outputs/checkpoints/final \
    --subject "Physics" \
    --question "What is gravity?" \
    --reference "Gravity is the force of attraction between masses." \
    --student "Gravity pulls things down."
```

## Evaluation service on the CPU or the GPU

`pipeline6.py` (the evaluation API, port 8006) runs its model where `EVAL_DEVICE` says. Set it before
the service starts. The process environment takes priority over the private, Git-ignored `.env`.
Move existing `.env.local` settings such as OCR_SERVER_URL and LangSmith credentials into `.env`.
The output limit caps each call. Smaller per-task budgets still apply. Zero retries disables
repeat grading attempts. Legacy MAX_EVAL_CONCURRENCY and MAX_CONCURRENT_EVALUATIONS override
their device-specific equivalents.

```dotenv
EVAL_DEVICE=auto

# CPU
EVAL_CPU_MAX_OUTPUT_TOKENS=1200
EVAL_CPU_MAX_RETRIES=2
EVAL_CPU_QUESTION_CONCURRENCY=8
EVAL_CPU_MAX_CONCURRENT=1

# GPU
EVAL_GPU_MAX_OUTPUT_TOKENS=1200
EVAL_GPU_MAX_RETRIES=2
EVAL_GPU_QUESTION_CONCURRENCY=8
EVAL_GPU_MAX_CONCURRENT=1
GPU_DTYPE=float32
GPU_MEMORY_FRACTION=0.45
USE_4BIT_QUANTIZATION=false

# Queue and page limits
MAX_WAITING_EVALUATIONS=4
PAGE_IMAGE_MAX_PAGES=40
WHOLE_SHEET_MAX_PAGES=40

# Optional settings
# HF_TOKEN=
# WANDB_API_KEY=
# WANDB_PROJECT=
# DATA_DIR=
# OUTPUT_DIR=
# CACHE_DIR=
# LANGSMITH_TRACING=
# LANGSMITH_ENDPOINT=
# LANGSMITH_API_KEY=
# LANGSMITH_AGENT_ID=
# LANGSMITH_AGENT_ENVIRONMENT=
# Answer mapping (see "How answers are matched to questions")
# ANSWER_MAPPER=whole
# MAPPER_USE_ANSWER_KEY=true
OCR_SERVER_URL=http://localhost:8000/ocrOutput
# Optional remote endpoint. Only connection failures trigger fallback.
OCR_FALLBACK_URL=
# OCR_SERVER_TOKEN=
```


| `EVAL_DEVICE` | Runs on |
|---------------|---------|
| `auto` (default) | the GPU when this PyTorch can use one, otherwise the CPU |
| `cpu` | the CPU, even on a machine with a GPU |
| `gpu` | the GPU. The service stops at startup and says why when it cannot have one |

```powershell
$env:EVAL_DEVICE = "gpu"     # or "cpu"; Remove-Item Env:EVAL_DEVICE goes back to auto
python -m uvicorn pipeline6:app --host 0.0.0.0 --port 8006
```

- The GPU needs the CUDA build of PyTorch in the Python that runs the service (see `requirements.txt`).
  `python gpu_check.py` tells you whether this Python can use the GPU.
- CPU uses float32. GPU defaults to float32. Changing precision can affect marks.
- `GET /health` shows `cuda` (the device in use) and `device_setting`.
- The OCR server has the same switch, `OCR_DEVICE` (AI-OCR README).

### How answers are matched to questions

`answer_mapper.py` decides which question every line of a sheet answers. It looks at the whole sheet at
once and weighs three things together: the label the student wrote, the order of the paper, and the
words of the line. One misread label or one lost page no longer sends the rest of the sheet to the
wrong questions. `student_labels.py` first turns the many ways of writing a label ("Q. No. 2 (B) 3)",
"2.B.3", "[B] [3]", "B - 3 -", "प्रश्न 2 (ब)") into one.

- A label counts more than a likeness. A wrong answer stays under the label the student gave it, also when
  it looks like the model answer of another question. Only the words of the question paper can overrule a
  label. The model answer helps to find an answer only where the label is missing or could mean several
  parts. It gives no marks here.
- Every placement that another question could claim almost as well, or that only the model answer
  decided, gets a note for the teacher.
- Both files are pure Python. A sheet takes about three seconds.

| Setting | Meaning |
|---------|---------|
| `ANSWER_MAPPER=whole` (default) | the mapper described above |
| `ANSWER_MAPPER=labels` | the older reader, which only follows the written labels |
| `MAPPER_USE_ANSWER_KEY=false` | never look at the model answers, not even to find an answer |

### Inspect one evaluation

Use these settings in the evaluator's private `.env` and restart the evaluator.

```env
EVAL_LOG_TEXT=true
LOG_SAVE=true
LOG_KEEP_DAYS=14
```

The console and `logs/pipeline6-YYYY-MM-DD.log` show the same evaluation. Follow today's
file from the project folder on Linux with `tail -F "logs/pipeline6-$(date +%F).log"`.
Search for the student ID on the evaluation start line, then follow its run ID. When
the backend supplies `X-Trace-Run-Id`, look for that backend run in both services.

| Agent | What to check |
| --- | --- |
| 1 | The question tree, marks, attempt limits, model answers and key sources |
| 2 | OCR characters per page before and after cleanup, and the cleaned page text |
| 3 | Text marks, diagram marks and criteria |
| 4 | Answer locations, confidence, fallback searches, missing and unplaced writing |
| 5 | Placement warnings and possible duplicates |
| 6 | Evidence selected for each part, including image pages and uncertain words |
| 7 | Marks for text and diagrams, scoring method and feedback |
| 8 | Raw sum across all parts, including alternatives |
| 9 | Counted and excluded choices, comparisons for deductions, review reasons and final score |

Use Agent 9's **FINAL** line for the score reported to the caller. For a missing answer,
compare the page from Agent 2 with the placement from Agent 4 and the evidence from Agent 6.
An image search can only run when the caller provides the original page images.

Full text includes student work and the teacher's answer key. Keep logs private. Set
`EVAL_LOG_TEXT=false` to hide the detailed text, or `LOG_SAVE=false` for console only.
The service reads settings at startup. The process environment takes priority over the file.
These controls are independent of telemetry and LangSmith.

### Linux production

Run from the evaluator directory in its own Python environment with `requirements.txt` installed.
For GPU use, install matching CUDA builds of PyTorch and torchvision first. Keep the private
`.env` on the server. The launcher starts one evaluator on port 8006 without reload.
Start OCR separately on port 8000 or configure `OCR_SERVER_URL` for another machine.

```bash
source venv/bin/activate
python run_production.py
```

To require CUDA on an L4, use this command in place of the last line. BF16 reduces weight
memory compared with float32. The default `GPU_MEMORY_FRACTION=0.45` can leave too little
room for float32, especially when sharing the GPU with OCR.

```bash
EVAL_DEVICE=gpu GPU_DTYPE=bfloat16 python run_production.py
```

From a second terminal, run `curl -fsS http://127.0.0.1:8006/ready` to check that the model
loaded and generated a test reply. The launcher listens on all interfaces. Restrict access
to trusted clients and set `INTERNAL_API_TOKEN` before exposing it to a network.

**Optional GPU acceleration.** Qwen2.5-VL uses PyTorch SDPA without extra kernels. For BF16
on a compatible Linux CUDA system, you can install [FlashAttention-2](https://github.com/Dao-AILab/flash-attention#installation-and-features)
once in the evaluator environment before starting the service. Building it may require
the CUDA toolkit and a C++ compiler. The launcher never installs packages.

```bash
python -m pip install packaging psutil ninja setuptools wheel
MAX_JOBS=4 python -m pip install --no-build-isolation -r requirements-gpu.txt "torch==$(python -c 'import torch; print(torch.__version__)')"
python -m pip check
```

## Configuration

| Setting | Value | File |
|---------|-------|------|
| Base Model | `Qwen/Qwen2.5-3B-Instruct` | `configs/model_config.py` |
| Quantization | NF4 4-bit + double quant | `configs/model_config.py` |
| LoRA Rank | 16 | `configs/lora_config.py` |
| LoRA Alpha | 32 | `configs/lora_config.py` |
| Target Modules | All linear (q/k/v/o/gate/up/down) | `configs/lora_config.py` |
| Max Seq Length | 1024 | `configs/model_config.py` |
| Epochs | 10 | `configs/training_config.py` |
| Batch Size | 2 × 4 accumulation = 8 effective | `configs/training_config.py` |
| Learning Rate | 2e-4 (cosine decay) | `configs/training_config.py` |
| Optimiser | paged_adamw_8bit | `configs/training_config.py` |

## Dataset Format

Each sample in the JSON array should have:

```json
{
  "subject": "Computer Science",
  "question": "What is Artificial Intelligence?",
  "maximum_marks": 5,
  "rubric": {
    "criteria": [
      {"name": "Core concept", "marks": 2, "description": "States the correct definition."},
      {"name": "Key points", "marks": 2, "description": "Includes supporting details."},
      {"name": "Clarity", "marks": 1, "description": "Clear explanation."}
    ]
  },
  "reference_answer": "AI is the simulation of human intelligence by machines.",
  "student_answer": "AI is when computers think like humans.",
  "evaluation": {
    "marks_awarded": 4,
    "criterion_scores": [
      {"criterion": "Core concept", "score": 2, "reason": "Main idea is correct."},
      {"criterion": "Key points", "score": 1, "reason": "Missing details."},
      {"criterion": "Clarity", "score": 1, "reason": "Clear enough."}
    ],
    "overall_feedback": "Good answer with minor gaps.",
    "strengths": ["Correct concept"],
    "improvements": ["Add more detail"]
  }
}
```

## GPU Requirements

- **Training**: ~6 GB VRAM with QLoRA (4-bit) on Qwen2.5-3B
- **Inference**: ~3 GB VRAM with 4-bit quantization
- Tested on: NVIDIA T4 (16 GB), RTX 3060 (12 GB)

## Optional: Merge LoRA adapter

For deployment without PEFT:

```bash
python model/merge.py \
    --adapter-path outputs/checkpoints/final \
    --output-path outputs/merged
```

## License

This project uses [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) under the Apache 2.0 license.
