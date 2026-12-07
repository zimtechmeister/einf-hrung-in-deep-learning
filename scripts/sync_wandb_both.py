"""Push training history, EDA figures, and final test evaluation artifacts
to BOTH W&B projects (eidl-thm/assignment2 and eidl-thm/Haub_Zechmeister_Block1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import WANDB_ENTITY, WANDB_PROJECTS


def sync_run_to_both_projects(
    *,
    run_name: str,
    config: dict,
    history: dict[str, list[float]] | None,
    summary: dict,
    images: dict[str, Path],
    projects: tuple[str, ...] = WANDB_PROJECTS,
    entity: str = WANDB_ENTITY,
    job_type: str = "train_and_eval",
) -> None:
    import wandb

    for project in projects:
        print(f"Syncing {run_name} -> {entity}/{project} ...")
        with wandb.init(
            entity=entity,
            project=project,
            name=run_name,
            config=config,
            job_type=job_type,
            reinit="finish_previous",
        ) as run:
            if history:
                n = len(history["train_loss"])
                for i in range(n):
                    run.log(
                        {
                            "epoch": i + 1,
                            "train/loss": history["train_loss"][i],
                            "train/acc": history["train_acc"][i],
                            "val/loss": history["val_loss"][i],
                            "val/acc": history["val_acc"][i],
                            "lr": history["lr"][i],
                        },
                        step=i + 1,
                    )

            img_payload = {}
            for key, path in images.items():
                if path and path.is_file():
                    img_payload[key] = wandb.Image(str(path))
            if img_payload:
                run.log(img_payload)

            for k, v in summary.items():
                run.summary[k] = v
        print(f"  Done syncing to {entity}/{project}!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-json", type=Path, required=True)
    args = parser.parse_args()

    bundle = json.loads(args.bundle_json.read_text(encoding="utf-8"))
    history = None
    if bundle.get("history_path") and Path(bundle["history_path"]).is_file():
        history = json.loads(Path(bundle["history_path"]).read_text(encoding="utf-8"))
    images = {k: Path(v) for k, v in bundle.get("images", {}).items()}
    sync_run_to_both_projects(
        run_name=bundle["run_name"],
        config=bundle["config"],
        history=history,
        summary=bundle["summary"],
        images=images,
    )


if __name__ == "__main__":
    main()
