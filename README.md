# Assignment 2 — CNN Implementation & Evaluation

**Group:** Valentin Haub & Tim Zechmeister  
**Final Model:** `FusedMBConvNet` trained from scratch with SAM + Model-EMA + Mixup (`774,104 / 800,000` parameters)  
**Held-out Test Results:** **92.00% Accuracy (230/250)** | **91.93% Macro-F1** | **0.2710 Test Loss**

## Weights & Biases Runs (logged to both projects)
- `eidl-thm/assignment2`:
  - Final model (`group_Haub_Zechmeister_run_id_20261207_210024`): https://forge.coreweave.com/wandb/eidl-thm/assignment2/runs/t0j8xopo
  - AdamW ablation (`group_Haub_Zechmeister_run_id_20261207_172051`): https://forge.coreweave.com/wandb/eidl-thm/assignment2/runs/s84vo6m7
  - EDA (`group_Haub_Zechmeister_run_id_20261207_224500_eda`): https://forge.coreweave.com/wandb/eidl-thm/assignment2/runs/s1dopwq5
- `eidl-thm/Haub_Zechmeister_Block1`:
  - Final model (`group_Haub_Zechmeister_run_id_20261207_210024`): https://forge.coreweave.com/wandb/eidl-thm/Haub_Zechmeister_Block1/runs/ryzxud2j
  - AdamW ablation (`group_Haub_Zechmeister_run_id_20261207_172051`): https://forge.coreweave.com/wandb/eidl-thm/Haub_Zechmeister_Block1/runs/wncfj5gu
  - EDA (`group_Haub_Zechmeister_run_id_20261207_224500_eda`): https://forge.coreweave.com/wandb/eidl-thm/Haub_Zechmeister_Block1/runs/42k0o2hr

## Directory Structure
- `one_pager.pdf` — 1-page 12 pt PDF summary of preprocessing, architecture, ablations, curves, and error analysis.
- `src/` — PyTorch pipeline (`config.py`, `dataset.py`, `eda.py`, `model.py`, `train.py`, `evaluate.py`, `utils.py`).
- `scripts/` — Offline image normalization/EXIF-stripping (`prepare_dataset.py`), experiment runner (`run_experiments_colab.py`), and W&B sync helper (`sync_wandb_both.py`).
- `submission/group_Haub_Zechmeister_run_id_20261207_210024_fused_mbconv_sam_best.pt` — Trained final model weights (`774,104` parameters).

## Quickstart

Install dependencies:
```bash
pip install -r requirements.txt
```

Place the `train/`, `val/`, and `test/` class folders in the repository root (or pass `--data-dir <path>`).

### 1. Offline Image Preparation (EXIF stripping, sRGB conversion, max 512 px)
```bash
python scripts/prepare_dataset.py --root . --max-size 512 --quality 90
```

### 2. Exploratory Data Analysis & Augmented Sample Verification
```bash
python -m src.eda --data-dir . --output-dir outputs/eda --image-size 224 --resize-mode pad_gray --aug-strength clothing_strong
```

### 3. Train Final Model (`FusedMBConvNet + SAM`, from scratch)
```bash
python -m src.train \
  --data-dir . \
  --output-dir outputs/final \
  --model fused_mbconv_net \
  --image-size 224 \
  --resize-mode pad_gray \
  --aug-strength clothing_strong \
  --epochs 180 \
  --batch-size 32 \
  --lr 2e-3 \
  --weight-decay 0.04 \
  --label-smoothing 0.08 \
  --mixup-alpha 0.25 \
  --mixup-prob 0.5 \
  --ema-decay 0.992 \
  --dropout 0.35 \
  --use-sam \
  --sam-rho 0.05 \
  --patience 55 \
  --seed 42
```

### 4. Evaluate Saved Weights on the Test Set
```bash
python -m src.evaluate \
  --checkpoint submission/group_Haub_Zechmeister_run_id_20261207_210024_fused_mbconv_sam_best.pt \
  --data-dir . \
  --split test \
  --output-dir outputs/eval_test
```
