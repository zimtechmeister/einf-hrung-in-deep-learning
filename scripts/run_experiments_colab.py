"""Colab GPU experiment benchmark script (strictly <= 800,000 params, val-only selection).

Runs systematically on the leak-free train/val split without ever touching test/,
comparing:
  0. Baseline check: Valentin's Run 5 checkpoint evaluated with unsmoothed val_loss & TTA
  1. Single <= 800k architectures (ClothingResSENet, FusedMBConvNet, ConvNeXtSEMicro)
     with AdamW vs SAM + Model-EMA + Mixup + OneCycleLR + early stopping on val_loss
  2. Diverse <= 800k 2-model ClothingEnsembleNet (e.g. ResSE-Slim + FusedMBConv-Slim
     or ConvNeXt-Slim, strictly sum(params) <= 800,000)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.config import MAX_PARAMETERS
from src.dataset import create_gpu_dataloaders
from src.model import MODEL_REGISTRY, ClothingEnsembleNet, build_model
from src.train import evaluate_loss_acc, run_training
from src.utils import assert_parameter_budget, count_parameters, get_device


def print_param_table() -> None:
    print("\n=== Parameter Budget Verification (Limit: 800,000) ===")
    counts = {}
    for name in MODEL_REGISTRY:
        m = build_model(name, num_classes=5)
        n = count_parameters(m)
        counts[name] = n
        print(f"  {name:<22} -> {n:>7,} params ({n / MAX_PARAMETERS * 100:5.1f}% of budget)")
    for a, b in [
        ("clothing_resse_slim", "fused_mbconv_slim"),
        ("clothing_resse_slim", "convnext_se_slim"),
        ("fused_mbconv_slim", "convnext_se_slim"),
    ]:
        comb = counts[a] + counts[b]
        status = "OK" if comb <= MAX_PARAMETERS else "EXCEEDS!"
        print(f"  Ensemble({a} + {b}) -> {comb:>7,} params [{status}]")
    print()


def eval_run5_baseline(data_dir: Path, data_bundle: dict) -> dict:
    device = get_device()
    ckpt_path = data_dir / "submission" / "group_Haub_Zechmeister_run_id_20261206_005317_ema_best_acc.pt"
    if not ckpt_path.is_file():
        print("Run 5 checkpoint not found, skipping baseline check.")
        return {}
    m = build_model("clothing_resse_net", num_classes=5).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_crit = nn.CrossEntropyLoss()
    vl1, va1 = evaluate_loss_acc(m, data_bundle["val"], val_crit, device, tta_views=1)
    vl2, va2 = evaluate_loss_acc(m, data_bundle["val"], val_crit, device, tta_views=2)
    vl4, va4 = evaluate_loss_acc(m, data_bundle["val"], val_crit, device, tta_views=4)
    res = {
        "name": "Run5_Valentin_Baseline",
        "params": count_parameters(m),
        "val_loss_tta1": round(vl1, 4),
        "val_acc_tta1": round(va1, 4),
        "val_loss_tta2": round(vl2, 4),
        "val_acc_tta2": round(va2, 4),
        "val_loss_tta4": round(vl4, 4),
        "val_acc_tta4": round(va4, 4),
    }
    print(
        f"[Baseline Run 5 ({res['params']:,} params)] "
        f"TTA1: acc={va1*100:.2f}% loss={vl1:.4f} | "
        f"TTA2: acc={va2*100:.2f}% loss={vl2:.4f} | "
        f"TTA4: acc={va4*100:.2f}% loss={vl4:.4f}"
    )
    return res


def build_and_eval_ensemble(
    ckpt_paths: list[Path],
    data_bundle: dict,
    save_path: Path,
    weights: list[float] | None = None,
) -> dict:
    device = get_device()
    submodels = []
    specs = []
    mean = None
    std = None
    classes = None
    image_size = None
    resize_mode = None

    for p in ckpt_paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        cfg = ck["config"]
        classes = ck["classes"]
        mean = ck["mean"]
        std = ck["std"]
        image_size = cfg["image_size"]
        resize_mode = cfg["resize_mode"]
        m = build_model(cfg["model_name"], num_classes=len(classes), dropout=cfg.get("dropout", 0.35))
        m.load_state_dict(ck["model_state_dict"])
        submodels.append(m)
        specs.append({"model_name": cfg["model_name"], "dropout": cfg.get("dropout", 0.35), "source": str(p)})

    ens = ClothingEnsembleNet(submodels=submodels, weights=weights, mode="prob").to(device)
    total_params = assert_parameter_budget(ens, MAX_PARAMETERS)
    val_crit = nn.CrossEntropyLoss()
    vl1, va1 = evaluate_loss_acc(ens, data_bundle["val"], val_crit, device, tta_views=1)
    vl2, va2 = evaluate_loss_acc(ens, data_bundle["val"], val_crit, device, tta_views=2)
    vl4, va4 = evaluate_loss_acc(ens, data_bundle["val"], val_crit, device, tta_views=4)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": ens.state_dict(),
            "config": {
                "model_name": "ensemble",
                "submodels": specs,
                "weights": weights or [1.0 / len(submodels)] * len(submodels),
                "ensemble_mode": "prob",
                "image_size": image_size,
                "resize_mode": resize_mode,
                "param_count": total_params,
            },
            "classes": classes,
            "mean": mean,
            "std": std,
            "param_count": total_params,
            "best_val_loss": vl1,
            "best_val_acc": va1,
            "run_name": save_path.stem,
        },
        save_path,
    )
    res = {
        "name": save_path.stem,
        "params": total_params,
        "val_loss_tta1": round(vl1, 4),
        "val_acc_tta1": round(va1, 4),
        "val_loss_tta2": round(vl2, 4),
        "val_acc_tta2": round(va2, 4),
        "val_loss_tta4": round(vl4, 4),
        "val_acc_tta4": round(va4, 4),
        "checkpoint": str(save_path),
    }
    print(
        f"[Ensemble {save_path.stem} ({total_params:,} / 800,000 params)] "
        f"TTA1: acc={va1*100:.2f}% loss={vl1:.4f} | "
        f"TTA2: acc={va2*100:.2f}% loss={vl2:.4f} | "
        f"TTA4: acc={va4*100:.2f}% loss={vl4:.4f}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/bench_outputs"))
    parser.add_argument(
        "--suite",
        choices=("check", "singles", "slim_ensemble", "tiny_3ensemble", "all"),
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--results-file", type=str, default="benchmark_results.json")
    args = parser.parse_args()

    print_param_table()
    if args.suite == "check":
        return

    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / args.results_file

    # Pre-cache uint8 dataset directly in GPU VRAM once for all experiments
    data_valentin = create_gpu_dataloaders(
        data_dir=data_dir,
        image_size=args.image_size,
        resize_mode="pad_gray",
        aug_strength="clothing_strong",
        batch_size=32,
    )

    results = []
    base_res = eval_run5_baseline(data_dir, data_valentin)
    if base_res:
        results.append(base_res)

    if args.suite in ("singles", "all"):
        single_experiments = [
            dict(model_name="clothing_resse_net", use_sam=True, sam_rho=0.05, lr=1.5e-3, wd=4e-2, seed=42, tag="resse_sam"),
            dict(model_name="fused_mbconv_net", use_sam=False, sam_rho=0.05, lr=2.0e-3, wd=4e-2, seed=42, tag="mbconv_adamw"),
            dict(model_name="fused_mbconv_net", use_sam=True, sam_rho=0.05, lr=2.0e-3, wd=4e-2, seed=42, tag="mbconv_sam"),
            dict(model_name="convnext_se_micro", use_sam=False, sam_rho=0.05, lr=2.0e-3, wd=5e-2, seed=42, tag="convnext_adamw"),
            dict(model_name="convnext_se_micro", use_sam=True, sam_rho=0.05, lr=2.0e-3, wd=5e-2, seed=42, tag="convnext_sam"),
        ]
        for exp in single_experiments:
            r = run_training(
                data_dir=data_dir,
                output_dir=out_dir,
                model_name=exp["model_name"],
                image_size=args.image_size,
                resize_mode="pad_gray",
                aug_strength="clothing_strong",
                epochs=args.epochs,
                lr=exp["lr"],
                weight_decay=exp["wd"],
                label_smoothing=0.08,
                mixup_alpha=0.25,
                mixup_prob=0.5,
                ema_decay=0.992,
                use_sam=exp["use_sam"],
                sam_rho=exp["sam_rho"],
                scheduler_name="onecycle",
                patience=45,
                seed=exp["seed"],
                run_tag=exp["tag"],
                use_wandb=False,
                data_bundle=data_valentin,
            )
            results.append(r)
            res_path.write_text(json.dumps(results, indent=2))

    if args.suite in ("slim_ensemble", "all"):
        slim_specs = [
            dict(model_name="clothing_resse_slim", use_sam=True, lr=1.6e-3, wd=4e-2, seed=42, tag="slim_resse_sam"),
            dict(model_name="fused_mbconv_slim", use_sam=True, lr=2.0e-3, wd=4e-2, seed=101, tag="slim_mbconv_sam"),
            dict(model_name="convnext_se_slim", use_sam=True, lr=2.0e-3, wd=5e-2, seed=202, tag="slim_convnext_sam"),
        ]
        slim_runs = {}
        for exp in slim_specs:
            r = run_training(
                data_dir=data_dir,
                output_dir=out_dir,
                model_name=exp["model_name"],
                image_size=args.image_size,
                resize_mode="pad_gray",
                aug_strength="clothing_strong",
                epochs=args.epochs,
                lr=exp["lr"],
                weight_decay=exp["wd"],
                label_smoothing=0.08,
                mixup_alpha=0.25,
                mixup_prob=0.5,
                ema_decay=0.992,
                use_sam=exp["use_sam"],
                sam_rho=0.05,
                scheduler_name="onecycle",
                patience=45,
                seed=exp["seed"],
                run_tag=exp["tag"],
                use_wandb=False,
                data_bundle=data_valentin,
            )
            results.append(r)
            slim_runs[exp["model_name"]] = r
            res_path.write_text(json.dumps(results, indent=2))

        # Evaluate all valid <= 800k 2-model ensembles (using best_val_loss checkpoints)
        pairs = [
            ("clothing_resse_slim", "fused_mbconv_slim"),
            ("clothing_resse_slim", "convnext_se_slim"),
            ("fused_mbconv_slim", "convnext_se_slim"),
        ]
        for a, b in pairs:
            ens_res = build_and_eval_ensemble(
                [Path(slim_runs[a]["best_loss_ckpt"]), Path(slim_runs[b]["best_loss_ckpt"])],
                data_bundle=data_valentin,
                save_path=out_dir / f"ensemble_{a}__{b}.pt",
            )
            results.append(ens_res)

        res_path.write_text(json.dumps(results, indent=2))

    if args.suite in ("tiny_3ensemble", "all"):
        tiny_specs = [
            dict(key="resse_s42", model_name="clothing_resse_tiny", use_sam=True, lr=1.7e-3, wd=4e-2, seed=42, tag="tiny_resse_s42"),
            dict(key="mbconv_s101", model_name="fused_mbconv_tiny", use_sam=True, lr=2.0e-3, wd=4e-2, seed=101, tag="tiny_mbconv_s101"),
            dict(key="convnext_s202", model_name="convnext_se_tiny", use_sam=True, lr=2.0e-3, wd=5e-2, seed=202, tag="tiny_convnext_s202"),
            dict(key="resse_s303", model_name="clothing_resse_tiny", use_sam=True, lr=1.7e-3, wd=4e-2, seed=303, tag="tiny_resse_s303"),
            dict(key="resse_s404", model_name="clothing_resse_tiny", use_sam=True, lr=1.7e-3, wd=4e-2, seed=404, tag="tiny_resse_s404"),
        ]
        tiny_runs = {}
        for exp in tiny_specs:
            r = run_training(
                data_dir=data_dir,
                output_dir=out_dir,
                model_name=exp["model_name"],
                image_size=args.image_size,
                resize_mode="pad_gray",
                aug_strength="clothing_strong",
                epochs=args.epochs,
                lr=exp["lr"],
                weight_decay=exp["wd"],
                label_smoothing=0.08,
                mixup_alpha=0.25,
                mixup_prob=0.5,
                ema_decay=0.992,
                use_sam=exp["use_sam"],
                sam_rho=0.05,
                scheduler_name="onecycle",
                patience=45,
                seed=exp["seed"],
                run_tag=exp["tag"],
                use_wandb=False,
                data_bundle=data_valentin,
            )
            results.append(r)
            tiny_runs[exp["key"]] = r
            res_path.write_text(json.dumps(results, indent=2))

        triples = [
            ("ensemble3_diverse", ["resse_s42", "mbconv_s101", "convnext_s202"]),
            ("ensemble3_2resse_mbconv", ["resse_s42", "resse_s303", "mbconv_s101"]),
            ("ensemble3_2resse_convnext", ["resse_s42", "resse_s303", "convnext_s202"]),
            ("ensemble3_3resse", ["resse_s42", "resse_s303", "resse_s404"]),
        ]
        for ens_name, keys in triples:
            for ckpt_key, suffix in [("best_loss_ckpt", "loss"), ("best_acc_ckpt", "acc")]:
                ens_res = build_and_eval_ensemble(
                    [Path(tiny_runs[k][ckpt_key]) for k in keys],
                    data_bundle=data_valentin,
                    save_path=out_dir / f"{ens_name}_{suffix}.pt",
                )
                results.append(ens_res)
        res_path.write_text(json.dumps(results, indent=2))

    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
