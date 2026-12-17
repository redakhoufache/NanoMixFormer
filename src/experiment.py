"""
Config loading and output layout:
    <output_dir>/<run>/                         checkpoints
    results/<run>/training/{metrics,figures}/
    results/<run>/inference/<eval>/{metrics,figures,preprocessed}/
"""

from pathlib import Path

import yaml


def load_config(path):
    """Loads a YAML config merged over the parent named by its `base:` key."""
    path = Path(path)
    cfg = yaml.safe_load(open(path))
    base = cfg.pop("base", None)
    if base:
        merged = load_config(path.parent / base)
        merged.update(cfg)
        cfg = merged
    cfg.setdefault("run_name", path.stem)
    return cfg


def training_paths(cfg):
    ckpt = Path(cfg["output_dir"]) / cfg["run_name"]
    root = Path(cfg["results_root"]) / cfg["run_name"] / "training"
    paths = {"checkpoints": ckpt, "metrics": root / "metrics", "figures": root / "figures"}
    for d in paths.values():
        d.mkdir(parents=True, exist_ok=True)
    return paths


def inference_paths(cfg, eval_name):
    root = Path(cfg["results_root"]) / cfg["run_name"] / "inference" / eval_name
    paths = {"metrics": root / "metrics", "figures": root / "figures", "preprocessed": root / "preprocessed"}
    for d in paths.values():
        d.mkdir(parents=True, exist_ok=True)
    return paths
