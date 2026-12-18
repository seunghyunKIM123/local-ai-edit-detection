# Understanding AI-Generated Image Detectors Through Controlled Image Edits

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Tables and figures (CPU)

`python -m local_edits report` uses the included aggregates to write five CSV tables and two PDF plots to `outputs/paper/`.

## Full experiment (GPU)

Use a BF16-capable CUDA GPU (tested on a 48 GB L40S). Place [COCO 2017](https://cocodataset.org/#download) `val2017/` and `annotations/instances_val2017.json` under one directory. Obtain [FLUX.1 Fill access](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev).

```bash
python -m pip install -r requirements-gpu.txt
hf auth login
python -m local_edits run --coco /path/to/coco
python -m local_edits analyze
```

- For a one-photo test, add `--limit 1 --out runs/smoke` to `run`.
- For parallel jobs, add `--shard INDEX COUNT` (zero-based) to `run` and share the output directory.
- Run `analyze` after all 3,570 photos finish. Results go to `runs/full/report/`.
