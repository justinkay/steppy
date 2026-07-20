import fcntl
from pathlib import Path

import wandb


def new_run_id():
    return wandb.util.generate_id()


def init_training_run(entity, project, name, config):
    if not project:
        return None
    return wandb.init(entity=entity, project=project, name=name, config=config)


def log_validation_result(config, result, lock_path):
    project = config.get("wandb_project")
    if not project:
        return
    try:
        lock_path = Path(lock_path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with wandb.init(
                entity=config.get("wandb_entity"),
                project=project,
                id=config["validation_wandb_id"],
                resume="allow",
                name=f"{Path(config['run_dir']).name}-validation",
                job_type="validation",
            ) as run:
                run.define_metric("checkpoint_step")
                run.define_metric("validation/*", step_metric="checkpoint_step")
                metrics = {
                    "checkpoint_step": result["step"],
                    "validation/mean_loss": result["mean_loss"],
                    **{
                        f"validation/{split}_loss": loss
                        for split, loss in result["losses"].items()
                    },
                }
                run.log(metrics)
    except Exception as exc:
        print(f"W&B validation logging failed: {exc}")
