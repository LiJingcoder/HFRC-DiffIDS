from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from exe_iiot import CONDITION_SETTINGS
from run_iiot_ablation import DATASETS, flatten, write_config


ROOT = Path(__file__).resolve().parent


MODEL_MATCH_KEYS = [
    ("data", "dataset"),
    ("data", "input_csv"),
    ("data", "max_rows"),
    ("data", "rows_per_label"),
    ("data", "balanced_label_col"),
    ("data", "normal_label_values"),
    ("data", "window_size"),
    ("data", "stride"),
    ("data", "window_mode"),
    ("data", "max_windows"),
    ("data", "train_window_ratios"),
    ("data", "eval_window_ratios"),
    ("data", "attack_flows_per_window"),
    ("data", "val_ratio"),
    ("data", "test_ratio"),
    ("data", "include_discrete"),
    ("train", "epochs"),
    ("train", "batch_size"),
    ("train", "lr"),
    ("diffusion", "layers"),
    ("diffusion", "channels"),
    ("diffusion", "nheads"),
    ("diffusion", "diffusion_embedding_dim"),
    ("diffusion", "beta_start"),
    ("diffusion", "beta_end"),
    ("diffusion", "num_steps"),
    ("diffusion", "schedule"),
    ("diffusion", "is_adp"),
    ("diffusion", "proj_t"),
    ("diffusion", "is_cross_t"),
    ("diffusion", "is_cross_s"),
    ("model", "timeemb"),
    ("model", "featureemb"),
    ("model", "target_strategy"),
    ("model", "use_guide"),
    ("condition", "setting"),
    ("condition", "use_A"),
    ("condition", "use_E"),
    ("condition", "use_U"),
]

EVAL_EXTRA_MATCH_KEYS = [
    ("eval", "batch_size"),
    ("score", "t_small"),
    ("score", "t_big"),
    ("score", "guide_w"),
    ("score", "aggregation"),
    ("score", "topk"),
    ("score", "normalization"),
    ("score", "threshold_metric"),
    ("score", "min_recall"),
    ("score", "main_method"),
]


def _nested_get(cfg: dict, key: tuple[str, str]):
    group, name = key
    return cfg.get(group, {}).get(name)


def _canonical(value):
    if isinstance(value, dict):
        return {k: _canonical(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def _matching_config(saved_config_path: Path, expected_config_path: Path, extra_keys: list[tuple[str, str]] | None = None) -> bool:
    if not saved_config_path.exists():
        return False
    try:
        saved = json.loads(saved_config_path.read_text(encoding="utf-8"))
        expected = yaml.safe_load(expected_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, yaml.YAMLError):
        return False
    keys = MODEL_MATCH_KEYS + (extra_keys or [])
    for key in keys:
        if _canonical(_nested_get(saved, key)) != _canonical(_nested_get(expected, key)):
            return False
    return True


def _matching_summary(summary_path: Path, config_path: Path) -> bool:
    return summary_path.exists() and _matching_config(
        summary_path.parent / "config.json",
        config_path,
        EVAL_EXTRA_MATCH_KEYS,
    )


def load_base_config() -> dict:
    with open(ROOT / "config" / "iiot.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_config(dataset: str, setting: str, args: argparse.Namespace) -> Path:
    base = load_base_config()
    ds = DATASETS[dataset]
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(ds["seed"])
    cfg["data"] = copy.deepcopy(ds["data"])
    cfg["data"].update(
        {
            "cache_dir": str(ROOT / "data" / "iiot_cache"),
            "window_size": args.window_size,
            "stride": args.stride,
            "window_mode": "ratio_composed",
            "max_windows": args.max_windows,
            "train_window_ratios": {"normal": 1.0, "all_attack": 0.0, "mixed": 0.0},
            "eval_window_ratios": {
                "normal": args.normal_ratio,
                "all_attack": args.all_attack_ratio,
                "mixed": args.mixed_ratio,
            },
            "attack_flows_per_window": args.attack_flows,
            "val_ratio": 0.2,
            "test_ratio": 0.2,
            "include_discrete": args.include_discrete,
        }
    )
    if args.max_rows is not None:
        cfg["data"]["max_rows"] = args.max_rows
        if "rows_per_label" in cfg["data"]:
            cfg["data"]["rows_per_label"] = max(1, args.max_rows // 2)
    cfg["train"]["epochs"] = args.epochs
    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["lr"] = args.lr
    cfg["train"]["valid_epoch_interval"] = max(args.epochs + 1, int(cfg["train"].get("valid_epoch_interval", 5)))
    cfg.setdefault("eval", {})["batch_size"] = args.eval_batch_size
    cfg["diffusion"]["layers"] = args.layers
    cfg["diffusion"]["channels"] = args.channels
    cfg["diffusion"]["nheads"] = args.nheads
    cfg["diffusion"]["diffusion_embedding_dim"] = args.diffusion_embedding_dim
    cfg["diffusion"]["num_steps"] = args.diffusion_steps
    cfg["diffusion"]["beta_start"] = args.beta_start
    cfg["diffusion"]["beta_end"] = args.beta_end
    cfg["diffusion"]["schedule"] = "linear"
    cfg["score"]["t_small"] = args.t_small
    cfg["score"]["t_big"] = args.t_big
    cfg["score"]["guide_w"] = args.guide_w
    cfg["score"]["aggregation"] = args.score_aggregation
    cfg["score"]["topk"] = args.score_topk
    cfg["score"]["normalization"] = args.score_normalization
    cfg["score"]["threshold_metric"] = args.threshold_metric
    cfg["score"]["min_recall"] = args.min_recall
    cfg["score"]["main_method"] = "guided"
    cfg["condition"] = {"setting": setting, **CONDITION_SETTINGS[setting]}
    cfg_path = ROOT / "config" / "iiot_model_ablation" / dataset / f"{setting}.yaml"
    write_config(cfg_path, cfg)
    return cfg_path


def run_exe(cfg_path: Path, out_dir: Path, args: argparse.Namespace, modelfolder: Path | None = None) -> None:
    cmd = [
        sys.executable,
        "exe_iiot.py",
        "--config",
        str(cfg_path.relative_to(ROOT / "config")),
        "--device",
        args.device,
        "--num_workers",
        str(args.num_workers),
        "--torch-threads",
        str(args.torch_threads),
        "--output-folder",
        str(out_dir),
    ]
    if modelfolder is not None:
        cmd.extend(["--modelfolder", str(modelfolder)])
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one HFRC-DiffIDS model per dataset, then evaluate A/E/U ablations")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--settings", nargs="+", default=list(CONDITION_SETTINGS))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--diffusion-embedding-dim", type=int, default=128)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=3000)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--attack-flows", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--include-discrete", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normal-ratio", type=float, default=0.3)
    parser.add_argument("--all-attack-ratio", type=float, default=0.6)
    parser.add_argument("--mixed-ratio", type=float, default=0.1)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=1e-2)
    parser.add_argument("--t-small", type=int, default=200)
    parser.add_argument("--t-big", type=int, default=400)
    parser.add_argument("--guide-w", type=float, default=1.0)
    parser.add_argument("--score-aggregation", default="mean", choices=["mean", "max", "topk_mean"])
    parser.add_argument("--score-topk", type=int, default=5)
    parser.add_argument(
        "--score-normalization",
        default="none",
        choices=["none", "feature_zscore", "feature_excess_zscore"],
    )
    parser.add_argument("--threshold-metric", default="f1", choices=["accuracy", "precision", "recall", "f1"])
    parser.add_argument("--min-recall", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / "save" / "iiot_model_ablation"
    rows = []
    for dataset in args.datasets:
        train_cfg = build_config(dataset, "A_E_U_full", args)
        model_dir = out_root / dataset / "trained_A_E_U_full"
        model_summary = model_dir / "iiot_eval_summary.json"
        print(f"\n===== Train HFRC-DiffIDS model {dataset} / A_E_U_full =====", flush=True)
        model_is_current = (model_dir / "model.pth").exists() and _matching_config(model_dir / "config.json", train_cfg)
        if args.skip_existing and model_is_current:
            print(f"Skip current model: {model_dir}", flush=True)
        else:
            run_exe(train_cfg, model_dir, args)

        for setting in args.settings:
            cfg_path = build_config(dataset, setting, args)
            eval_dir = out_root / dataset / f"eval_{setting}"
            summary_path = eval_dir / "iiot_eval_summary.json"
            print(f"\n===== Eval HFRC-DiffIDS {dataset} model with {setting} condition =====", flush=True)
            if setting == "A_E_U_full":
                if args.skip_existing and _matching_summary(summary_path, cfg_path):
                    print(f"Skip current eval: {eval_dir}", flush=True)
                elif _matching_summary(model_summary, cfg_path):
                    if eval_dir != model_dir:
                        eval_dir.mkdir(parents=True, exist_ok=True)
                        summary = json.loads(model_summary.read_text(encoding="utf-8"))
                        summary["model_folder"] = str(eval_dir) + "/"
                        summary["loaded_model_folder"] = str(model_dir)
                        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                        (eval_dir / "config.json").write_text(
                            (model_dir / "config.json").read_text(encoding="utf-8"),
                            encoding="utf-8",
                        )
                else:
                    run_exe(cfg_path, eval_dir, args, modelfolder=model_dir)
            elif args.skip_existing and _matching_summary(summary_path, cfg_path):
                print(f"Skip current eval: {eval_dir}", flush=True)
            else:
                run_exe(cfg_path, eval_dir, args, modelfolder=model_dir)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["trained_model_folder"] = str(model_dir)
            for method in ["small", "big", "guided"]:
                row = flatten(summary, method)
                row["trained_model_folder"] = str(model_dir)
                rows.append(row)

    df = pd.DataFrame(rows)
    result_dir = ROOT / "results" / "iiot_model_ablation"
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "hfrc_diffids_model_ablation_summary.csv"
    md_path = result_dir / "hfrc_diffids_model_ablation_summary.md"
    json_path = result_dir / "hfrc_diffids_model_ablation_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
    print(f"\nSaved: {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
