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


ROOT = Path(__file__).resolve().parent


DATASETS = {
    "ton_iot": {
        "seed": 201,
        "data": {
            "dataset": "ton_iot",
            "input_csv": "/Users/lijing/Desktop/论文实验/TON-IoT/total.csv",
            "max_rows": 120000,
            "balanced_label_col": "label",
            "rows_per_label": 60000,
            "normal_label_values": [0, "N", "Normal", "BENIGN", "Benign"],
        },
    },
    "cic_iot_2023": {
        "seed": 202,
        "data": {
            "dataset": "cic_iot_2023",
            "input_csv": "/Users/lijing/Desktop/论文实验/CIC_IOT_Dataset2023/MERGED_CSV/Merged*.csv",
            "max_rows": 120000,
            "balanced_label_col": "Label",
            "rows_per_label": 60000,
            "normal_label_values": ["BENIGN", "benign", 0],
        },
    },
    "cicids_2017": {
        "seed": 203,
        "data": {
            "dataset": "cicids_2017",
            "input_csv": "/Users/lijing/Desktop/论文实验/CICIDS-2017/*.csv",
            "max_rows": 160000,
            "balanced_label_col": "label",
            "rows_per_label": 80000,
            "normal_label_values": [0, "N", "BENIGN", "Benign"],
        },
    },
    "cse_cicids_2018": {
        "seed": 204,
        "data": {
            "dataset": "cse_cicids_2018",
            "input_csv": "/Users/lijing/Desktop/论文实验/CSE-CICIDS-2018-improved/*.csv",
            "max_rows": 120000,
            "balanced_label_col": "Label",
            "rows_per_label": 60000,
            "normal_label_values": ["BENIGN", "Benign", 0],
        },
    },
    "iot23": {
        "seed": 205,
        "data": {
            "dataset": "iot23",
            "input_csv": "/Users/lijing/Desktop/论文实验/IOT-23/iot_23_datasets_small.tar.gz",
            "max_rows": 160000,
            "normal_label_values": ["Benign", "BENIGN", "benign"],
        },
    },
}


def load_base_config() -> dict:
    with open(ROOT / "config" / "iiot.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_config(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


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
            "include_discrete": True,
        }
    )
    if args.max_rows is not None:
        cfg["data"]["max_rows"] = args.max_rows
        if "rows_per_label" in cfg["data"]:
            cfg["data"]["rows_per_label"] = max(1, args.max_rows // 2)
    cfg["train"]["epochs"] = args.epochs
    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["valid_epoch_interval"] = max(args.epochs + 1, int(cfg["train"].get("valid_epoch_interval", 5)))
    cfg.setdefault("eval", {})["batch_size"] = args.eval_batch_size
    cfg["diffusion"]["num_steps"] = args.diffusion_steps
    cfg["diffusion"]["beta_start"] = args.beta_start
    cfg["diffusion"]["beta_end"] = args.beta_end
    cfg["diffusion"]["schedule"] = "linear"
    cfg["score"]["t_small"] = args.t_small
    cfg["score"]["t_big"] = args.t_big
    cfg["score"]["guide_w"] = args.guide_w
    cfg["score"]["threshold_metric"] = args.threshold_metric
    cfg["score"]["min_recall"] = args.min_recall
    cfg["score"]["main_method"] = "guided"
    cfg["condition"] = {"setting": setting, **CONDITION_SETTINGS[setting]}
    cfg_path = ROOT / "config" / "iiot_ablation" / dataset / f"{setting}.yaml"
    write_config(cfg_path, cfg)
    return cfg_path


def flatten(summary: dict, method: str) -> dict:
    result = summary["method_results"][method]
    flow = result["flow_level"]
    val = result["threshold_selection"]
    window = result["window_level"]
    mixed = result.get("mixed_window_flow_level") or {}
    params = summary["diffusion_params"]
    return {
        "dataset": summary["dataset"],
        "condition_setting": summary["condition_setting"],
        "method": method,
        "threshold": result["threshold"],
        "val_accuracy": val.get("accuracy"),
        "val_precision": val.get("precision"),
        "val_recall": val.get("recall"),
        "val_f1": val.get("f1"),
        "flow_accuracy": flow.get("accuracy"),
        "flow_precision": flow.get("precision"),
        "flow_recall": flow.get("recall"),
        "flow_f1": flow.get("f1"),
        "flow_auroc": flow.get("auroc"),
        "flow_aupr": flow.get("aupr"),
        "window_accuracy": window.get("accuracy"),
        "window_f1": window.get("f1"),
        "mixed_flow_accuracy": mixed.get("accuracy"),
        "mixed_flow_precision": mixed.get("precision"),
        "mixed_flow_recall": mixed.get("recall"),
        "mixed_flow_f1": mixed.get("f1"),
        "num_steps": params["num_steps"],
        "t_small": params["t_small"],
        "t_big": params["t_big"],
        "guide_w": params["guide_w"],
        "test_windows": summary["test_windows"],
        "test_attack_flow_ratio": summary["test_attack_flow_ratio"],
        "model_folder": summary["model_folder"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run legacy HFRC-DiffIDS A/E/U ablation experiments")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--settings", nargs="+", default=list(CONDITION_SETTINGS))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=3000)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--attack-flows", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--normal-ratio", type=float, default=0.3)
    parser.add_argument("--all-attack-ratio", type=float, default=0.6)
    parser.add_argument("--mixed-ratio", type=float, default=0.1)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=1e-2)
    parser.add_argument("--t-small", type=int, default=200)
    parser.add_argument("--t-big", type=int, default=400)
    parser.add_argument("--guide-w", type=float, default=1.0)
    parser.add_argument("--threshold-metric", default="f1", choices=["accuracy", "precision", "recall", "f1"])
    parser.add_argument("--min-recall", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / "save" / "iiot_ablation"
    rows = []
    for dataset in args.datasets:
        for setting in args.settings:
            cfg_path = build_config(dataset, setting, args)
            out_dir = out_root / dataset / setting
            summary_path = out_dir / "iiot_eval_summary.json"
            print(f"\n===== HFRC-DiffIDS legacy {dataset} / {setting} =====", flush=True)
            if not (args.skip_existing and summary_path.exists()):
                subprocess.run(
                    [
                        sys.executable,
                        "exe_iiot.py",
                        "--config",
                        str(cfg_path.relative_to(ROOT / "config")),
                        "--device",
                        args.device,
                        "--num_workers",
                        str(args.num_workers),
                        "--output-folder",
                        str(out_dir),
                    ],
                    cwd=ROOT,
                    check=True,
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for method in ["small", "big", "guided"]:
                rows.append(flatten(summary, method))

    df = pd.DataFrame(rows)
    result_dir = ROOT / "results" / "iiot_ablation"
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "hfrc_diffids_ablation_summary.csv"
    md_path = result_dir / "hfrc_diffids_ablation_summary.md"
    json_path = result_dir / "hfrc_diffids_ablation_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
    print(f"\nSaved: {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
