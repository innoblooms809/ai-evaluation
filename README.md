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
# Marking of written answers (see "How a written answer is marked")
# MARK_BY=pieces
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

### How a written answer is marked

`marking_plan.py` first says what the marks of a part are for. The teacher's marking scheme decides. Without
one, the question does: "What is biodiversity? Write any four steps to conserve it." (3 marks) gives 1 mark
for the definition and ½ for each of four steps.

Definitions, reasons, lists, differences, explanations and flow charts are then marked piece by piece
(`answer_points.py`):

1. Code cuts the answer into its statements: a sentence, a list entry, a name, a table row, an arrow of a chart.
2. The model is asked about each statement on its own: which marking line does it answer, and is it right?
   It is not asked for a mark, because a small model guesses marks, and guesses low. The service reads how
   sure the model is of "right" and of "wrong".
3. Code compares each statement with the points of the model answer. A statement that says the same is
   more likely right. Spelling slips are allowed, but "anaerobic" is not "aerobic". A statement that says the
   opposite ("the pressure increases" for "decreases"), turns a comparison round ("iron is stronger than
   steel"), or gives one thing what belongs to another ("metals are brittle", "the lungs pump the blood"),
   does not agree. A doubtful statement also gains or loses a little by the rest of the answer.
4. Code adds up the marks of the right statements. The model writes the feedback below them, so that it
   fits the marks. What was missing is read from the model answer.
5. When the decision on a statement was close, and the other decision would change the marks, the answer gets
   a note for the teacher: "The AI was not sure: “…” was counted as right". The app shows it as "Verify".

The reason given for a mark names the right and the wrong statements in the student's own words.

Marked as a whole, as before: calculations, letters, essays, programs, language exercises ("Change the
voice"), questions with a drawing, answers without a model answer, and answers whose scheme says in words
how to give the marks. Multiple choice, true or false and the like are marked by rule.

| Setting | Meaning |
|---------|---------|
| `MARK_BY=pieces` (default) | as described above |
| `MARK_BY=whole` | the model gives one reply with the marks of the whole answer, as before |

Measured on 370 real answers of one Science paper (class 10) and on invented answers in other subjects. The
fair marks come from reading each answer beside the model answer, not from a teacher. The model was
Qwen2.5-VL-3B in a 6-bit version on a CPU, not the full model of the service.

| Answers | Fair marks | Before | Now | Average miss per answer |
|---------|-----------|--------|-----|-------------------------|
| 146 real ones, looked at for the first time | 189.5 | 115 | 177.5 | 0.56 → 0.19 |
| the same ones, after learning from the misses | 189.5 | 115 | 183.5 | 0.56 → 0.14 |
| 224 real ones used to build it | 278.5 | 205.5 | 285.5 | 0.42 → 0.08 |
| 30 invented ones, other subjects, for the first time | 40.5–44 | not measured | 45 | 0.15 |
| 30 invented ones, half of them with a typical wrong statement, for the first time | 39.5–40.5 | 28 | 44 | 0.65 → 0.27 |
| 30 more of that kind, for the first time | 37 | not measured | 35.5 | 0.32 |
| these 60, after learning from the misses | 76.5–77.5 | not measured | 80 | 0.08 |

Of the 370 real answers 315 now get the fair marks, 34 are ½ off and 21 are 1 or 2 marks off. "Verify" is shown on
65 of them, about 6 on a sheet of 35 answers, and 26 of the 55 answers with wrong marks are among these 65. Of the
305 answers without the note 29 are still wrong, all but one by ½ or 1 mark.

Known limits:

- A wrong statement still counts now and then, mostly for ½ or 1 mark, and "Verify" does not catch all of them.
  The teacher has the last word.
- A wrong statement that the small model itself believes ("a lake goes to the sea", "plastic is heavy and
  costly") passes without the note. A right statement in quite other words than the model answer can be missed.
- In Hindi, Marathi and Arabic the small model is often sure of a wrong statement: it gave marks to 7 of
  18 wrong test answers. Check the marks of such papers by hand.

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

### Stopping an evaluation

A request to `/evaluate-text`, `/v1/evaluate`, `/evaluate-paper` or `/preprocess-exam` can be stopped
while it waits or runs. The model ends at its next token, nothing of the evaluation is kept, and the next
one starts at once. A file it had sent to the OCR server is stopped there too. The ViaExam backend does
this when a teacher presses **Stop** (`cancellation.py`, the same file as in the OCR server).

- **By its id.** Send `X-Cancel-Id` (or `X-Trace-Run-Id`) with the request, then:

  ```bash
  curl -X POST "http://localhost:8006/v1/cancel" \
    -H "Content-Type: application/json" \
    -d '{"run_id": "<the id you sent>"}'
  ```

  It answers when the work is over, after 8 seconds at the latest:
  `{"status": "success", "run_id": "…", "found": 1, "stopped": true}`. `found` is how many requests
  with this id were here. `stopped` is false while one of them is still ending. A request with this id
  that arrives in the next 10 minutes is refused, because it may still have been on its way.
- **By hanging up.** A request also ends when its caller closes the connection.

The stopped request gets HTTP 499 with `"error": "canceled"`. When `INTERNAL_API_TOKEN` is set,
`/v1/cancel` needs the `X-Internal-Token` header like the other calls.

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
