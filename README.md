# Understanding AI-Generated Image Detectors Through Controlled Image Edits

## Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the tables and figures

Run `python -m local_edits report` to rebuild five CSV tables and two PDF plots in `outputs/paper/` from the included aggregates. This step runs on CPU.

## Rerun the experiment from COCO

Use a CUDA GPU with BF16 support (tested on a 48 GB L40S). Download [COCO 2017](https://cocodataset.org/#download) so the data root contains `val2017/` and `annotations/instances_val2017.json`. Accept the [FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) before signing in.

```bash
python -m pip install -r requirements-gpu.txt
hf auth login
python -m local_edits run --coco /path/to/coco
python -m local_edits analyze
```

To test one photograph first, append `--limit 1 --out runs/smoke` to `run`. The full run scores 85,680 images from 3,570 photographs. For parallel runs, use `--shard INDEX COUNT` with indices `0` through `COUNT-1` and a shared output directory. Run `analyze` once all shards finish to write `runs/full/report/`.
