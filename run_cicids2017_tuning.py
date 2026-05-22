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
from run_iiot_model_ablation import _canonical


ROOT = Path(__file__).resolve().parent
DATASET = "cicids_2017"
SETTINGS = ["no_A_no_E_no_U", "A_E_U_full"]


def load_base_config() -> dict:
    with open(ROOT / "config" / "iiot.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def trial_name(args: argparse.Namespace, layers: int) -> str:
    lr_tag = str(args.lr).replace(".", "p").replace("-", "m")
    return (
        f"L{layers}_C{args.channels}_H{args.nheads}_"
        f"ep{args.epochs}_rows{args.max_rows}_mw{args.max_windows}_"
        f"w{args.window_size}_disc{int(args.include_discrete)}_lr{lr_tag}"
    )


def build_config(args: argparse.Namespace, layers: int, setting: str, name: str) -> tuple[Path, dict]:
    base = load_base_config()
    ds = DATASETS[DATASET]
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(ds["seed"])
    cfg["data"] = copy.deepcopy(ds["data"])
    cfg["data"].update(
        {
            "cache_dir": str(ROOT / "data" / "iiot_cache"),
            "max_rows": args.max_rows,
            "rows_per_label": max(1, args.max_rows // 2),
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
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "include_discrete": args.include_discrete,
        }
    )
    cfg["train"]["epochs"] = args.epochs
    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["lr"] = args.lr
    cfg["train"]["valid_epoch_interval"] = args.valid_epoch_interval
    cfg.setdefault("eval", {})["batch_size"] = args.eval_batch_size
    cfg["diffusion"]["layers"] = layers
    cfg["diffusion"]["channels"] = args.channels
    cfg["diffusion"]["nheads"] = args.nheads
    cfg["diffusion"]["diffusion_embedding_dim"] = args.diffusion_embedding_dim
    cfg["diffusion"]["num_steps"] = args.diffusion_steps
    cfg["diffusion"]["beta_start"] = args.beta_start
    cfg["diffusion"]["beta_end"] = args.beta_end
    cfg["diffusion"]["schedule"] = "linear"
    cfg["model"]["timeemb"] = args.timeemb
    cfg["model"]["featureemb"] = args.featureemb
    cfg["model"]["use_guide"] = args.use_guide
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

    cfg_path = ROOT / "config" / "cicids2017_tuning" / name / f"{setting}.yaml"
    write_config(cfg_path, cfg)
    return cfg_path, cfg


def same_config(saved_config_path: Path, expected: dict) -> bool:
    if not saved_config_path.exists():
        return False
    try:
        saved = json.loads(saved_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return _canonical(saved) == _canonical(expected)


def run_exe(
    cfg_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    modelfolder: Path | None = None,
) -> None:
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


def load_rows(summary_path: Path, name: str, layers: int, args: argparse.Namespace, trained_dir: Path) -> list[dict]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["trained_model_folder"] = str(trained_dir)
    rows = []
    for method in ["small", "big", "guided"]:
        row = flatten(summary, method)
        row.update(
            {
                "trial": name,
                "layers": layers,
                "channels": args.channels,
                "nheads": args.nheads,
                "epochs": args.epochs,
                "lr": args.lr,
                "max_rows": args.max_rows,
                "max_windows": args.max_windows,
                "window_size": args.window_size,
                "include_discrete": args.include_discrete,
                "trained_model_folder": str(trained_dir),
            }
        )
        rows.append(row)
    return rows


def write_results(rows: list[dict]) -> None:
    result_dir = ROOT / "results" / "cicids2017_tuning"
    result_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = result_dir / "cicids2017_tuning_summary.csv"
    md_path = result_dir / "cicids2017_tuning_summary.md"
    json_path = result_dir / "cicids2017_tuning_summary.json"
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(["trial", "condition_setting", "method"], keep="last")
    df = df.sort_values(["layers", "trial", "condition_setting", "method"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")

    guided = df[df["method"].eq("guided")]
    pivot = guided.pivot_table(index=["trial", "layers"], columns="condition_setting", values="flow_f1")
    pivot.to_csv(result_dir / "cicids2017_tuning_guided_flow_f1_pivot.csv")
    best = guided.sort_values("flow_f1", ascending=False).head(10)
    best.to_csv(result_dir / "cicids2017_tuning_top_guided.csv", index=False)

    print(f"\nSaved: {csv_path}")
    print("\nGuided flow F1 pivot:")
    print(pivot.round(4).to_string())
    print("\nTop guided rows:")
    cols = [
        "trial",
        "condition_setting",
        "layers",
        "flow_f1",
        "flow_auroc",
        "flow_aupr",
        "window_f1",
        "mixed_flow_f1",
    ]
    print(best[cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune HFRC-DiffIDS on CICIDS-2017 without overwriting final models")
    parser.add_argument("--layers", nargs="+", type=int, default=[2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--diffusion-embedding-dim", type=int, default=128)
    parser.add_argument("--timeemb", type=int, default=128)
    parser.add_argument("--featureemb", type=int, default=16)
    parser.add_argument("--use-guide", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-rows", type=int, default=120000)
    parser.add_argument("--max-windows", type=int, default=3000)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--attack-flows", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--normal-ratio", type=float, default=0.3)
    parser.add_argument("--all-attack-ratio", type=float, default=0.6)
    parser.add_argument("--mixed-ratio", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--include-discrete", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--valid-epoch-interval", type=int, default=9999)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    all_rows: list[dict] = []
    out_root = ROOT / "save" / "cicids2017_tuning"
    for layers in args.layers:
        name = trial_name(args, layers)
        print(f"\n===== CICIDS-2017 tuning trial: {name} =====", flush=True)

        train_cfg_path, train_cfg = build_config(args, layers, "A_E_U_full", name)
        trained_dir = out_root / name / "trained_A_E_U_full"
        train_summary = trained_dir / "iiot_eval_summary.json"
        if args.skip_existing and (trained_dir / "model.pth").exists() and same_config(trained_dir / "config.json", train_cfg):
            print(f"Skip existing trained model: {trained_dir}", flush=True)
        else:
            run_exe(train_cfg_path, trained_dir, args)

        all_rows.extend(load_rows(train_summary, name, layers, args, trained_dir))

        eval_cfg_path, eval_cfg = build_config(args, layers, "no_A_no_E_no_U", name)
        eval_dir = out_root / name / "eval_no_A_no_E_no_U"
        eval_summary = eval_dir / "iiot_eval_summary.json"
        if args.skip_existing and eval_summary.exists() and same_config(eval_dir / "config.json", eval_cfg):
            print(f"Skip existing eval: {eval_dir}", flush=True)
        else:
            run_exe(eval_cfg_path, eval_dir, args, modelfolder=trained_dir)
        all_rows.extend(load_rows(eval_summary, name, layers, args, trained_dir))

    write_results(all_rows)


if __name__ == "__main__":
    main()
