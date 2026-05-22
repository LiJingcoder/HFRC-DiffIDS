from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm

from dataset_iiot import get_dataloader
from main_model import HFRCDiffIDS
from utils import train


CONDITION_SETTINGS = {
    "no_A_no_E_no_U": {"use_A": False, "use_E": False, "use_U": False},
    "A_E_U_full": {"use_A": True, "use_E": True, "use_U": True},
}


class HFRCDiffIDS_IIoT(HFRCDiffIDS):
    def __init__(self, config, device, target_dim: int, seq_len: int):
        super(HFRCDiffIDS_IIoT, self).__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        for_pattern_mask = batch["hist_mask"].to(self.device).float()
        cond_mask = batch["cond_mask"].to(self.device).float()
        coeffs = None
        if self.config["model"]["use_guide"]:
            coeffs = batch["coeffs"].to(self.device).float()

        # Dataset stores [feature_dim, window_size]. HFRC-DiffIDS trains on [target_dim, seq_len],
        # so target_dim is the flow position and seq_len is the feature axis.
        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        for_pattern_mask = for_pattern_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        if self.config["model"]["use_guide"]:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            coeffs,
            cond_mask,
        )


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def one_step_x0(model: HFRCDiffIDS_IIoT, batch: dict, t_value: int):
    (
        observed_data,
        observed_mask,
        observed_tp,
        _,
        _,
        _,
        coeffs,
        cond_mask,
    ) = model.process_data(batch)
    t_index = max(0, min(model.num_steps - 1, int(t_value) - 1))
    t = torch.full((observed_data.shape[0],), t_index, device=model.device, dtype=torch.long)
    current_alpha = model.alpha_torch[t]
    noise = torch.randn_like(observed_data)
    x_t = current_alpha.sqrt() * observed_data + (1.0 - current_alpha).sqrt() * noise
    side_info = model.get_side_info(observed_tp, cond_mask)
    if model.use_guide:
        itp_info = coeffs.unsqueeze(1)
    else:
        itp_info = cond_mask * observed_data
    total_input = model.set_input_to_diffmodel(x_t, observed_data, cond_mask)
    eps_pred = model.diffmodel(total_input, side_info, t, itp_info, cond_mask)
    x0_hat = (x_t - (1.0 - current_alpha).sqrt() * eps_pred) / current_alpha.sqrt().clamp_min(1e-12)
    return observed_data, x_t, eps_pred, x0_hat, current_alpha


def reduce_flow_residual(residual: torch.Tensor, aggregation: str, topk: int) -> torch.Tensor:
    if aggregation == "mean":
        return residual.mean(dim=2)
    if aggregation == "max":
        return residual.max(dim=2).values
    if aggregation == "topk_mean":
        k = max(1, min(int(topk), residual.shape[2]))
        return residual.topk(k, dim=2).values.mean(dim=2)
    raise ValueError(f"Unsupported score aggregation: {aggregation}")


def reduce_flow_residual_np(residual: np.ndarray, aggregation: str, topk: int) -> np.ndarray:
    if aggregation == "mean":
        return residual.mean(axis=2)
    if aggregation == "max":
        return residual.max(axis=2)
    if aggregation == "topk_mean":
        k = max(1, min(int(topk), residual.shape[2]))
        part = np.partition(residual, residual.shape[2] - k, axis=2)[:, :, -k:]
        return part.mean(axis=2)
    raise ValueError(f"Unsupported score aggregation: {aggregation}")


def collect_diffusionad_residuals(
    model,
    loader,
    t_small: int,
    t_big: int,
    guide_w: float,
):
    model.eval()
    scores = {"small": [], "big": [], "guided": []}
    flow_y, window_y = [], []
    with torch.no_grad():
        with tqdm(loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch in it:
                x0, x_ts, eps_s, x_hat_s, alpha_s = one_step_x0(model, batch, t_small)
                _, _, _, x_hat_b, _ = one_step_x0(model, batch, t_big)
                sqrt_ab_s = alpha_s.sqrt()
                sqrt_omab_s = (1.0 - alpha_s).sqrt()
                n_ts = sqrt_ab_s * x_hat_b + sqrt_omab_s * eps_s
                eps_guided = eps_s - sqrt_omab_s * float(guide_w) * (n_ts - x_ts)
                x_hat_g = (x_ts - sqrt_omab_s * eps_guided) / sqrt_ab_s.clamp_min(1e-12)

                scores["small"].append(((x0 - x_hat_s) ** 2).cpu().numpy())
                scores["big"].append(((x0 - x_hat_b) ** 2).cpu().numpy())
                scores["guided"].append(((x0 - x_hat_g) ** 2).cpu().numpy())
                flow_y.append(batch["flow_y"].numpy())
                window_y.append(batch["label"].numpy())
    out = {k: np.concatenate(v, axis=0) for k, v in scores.items()}
    out["flow_y"] = np.concatenate(flow_y, axis=0)
    out["window_y"] = np.concatenate(window_y, axis=0)
    return out


def residuals_to_scores(
    val_raw: dict,
    test_raw: dict,
    aggregation: str,
    topk: int,
    normalization: str,
) -> tuple[dict, dict]:
    val_out = {"flow_y": val_raw["flow_y"], "window_y": val_raw["window_y"]}
    test_out = {"flow_y": test_raw["flow_y"], "window_y": test_raw["window_y"]}
    normal_mask = val_raw["flow_y"].astype(bool) == 0
    for method in ["small", "big", "guided"]:
        val_res = val_raw[method]
        test_res = test_raw[method]
        if normalization in {"feature_zscore", "feature_excess_zscore"}:
            baseline = val_res[normal_mask]
            if baseline.size == 0:
                baseline = val_res.reshape(-1, val_res.shape[-1])
            loc = baseline.mean(axis=0).reshape(1, 1, -1)
            scale = (baseline.std(axis=0) + 1e-6).reshape(1, 1, -1)
            val_res = (val_res - loc) / scale
            test_res = (test_res - loc) / scale
            if normalization == "feature_excess_zscore":
                val_res = np.maximum(val_res, 0.0)
                test_res = np.maximum(test_res, 0.0)
        elif normalization != "none":
            raise ValueError(f"Unsupported score normalization: {normalization}")
        val_out[method] = reduce_flow_residual_np(val_res, aggregation, topk)
        test_out[method] = reduce_flow_residual_np(test_res, aggregation, topk)
    return val_out, test_out


def metric_dict(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float | None]:
    pred = (score > threshold).astype(np.int64)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    if len(np.unique(y)) > 1:
        out["auroc"] = float(roc_auc_score(y, score))
        out["aupr"] = float(average_precision_score(y, score))
    else:
        out["auroc"] = None
        out["aupr"] = None
    return out


def choose_threshold(y: np.ndarray, score: np.ndarray, select_metric: str, min_recall: float):
    y = y.reshape(-1).astype(np.int64)
    score = score.reshape(-1)
    if len(np.unique(y)) < 2:
        threshold = float(np.quantile(score, 0.99))
        result = metric_dict(y, score, threshold)
        result.update({"threshold": threshold, "threshold_mode": "normal_validation_q99"})
        return threshold, result
    candidates = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 1001)))
    best = None
    for threshold in candidates:
        result = metric_dict(y, score, float(threshold))
        if float(result["recall"] or 0.0) < min_recall:
            continue
        key = (
            float(result[select_metric] or 0.0),
            float(result["f1"] or 0.0),
            float(result["accuracy"] or 0.0),
        )
        if best is None or key > best["key"]:
            best = {"key": key, "threshold": float(threshold), **result}
    if best is None:
        return choose_threshold(y, score, select_metric, 0.0)
    best.pop("key", None)
    best["threshold_mode"] = f"best_{select_metric}_on_validation_flows"
    best["min_recall"] = float(min_recall)
    return float(best["threshold"]), best


def masked_metrics(flow_y: np.ndarray, score: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    if not np.any(mask):
        return {}
    return metric_dict(flow_y[mask].reshape(-1), score[mask].reshape(-1), threshold)


def evaluate_method(method: str, val_out: dict, test_out: dict, select_metric: str, min_recall: float) -> dict:
    threshold, threshold_info = choose_threshold(val_out["flow_y"], val_out[method], select_metric, min_recall)
    flow_y = test_out["flow_y"]
    score = test_out[method]
    window_y = test_out["window_y"]
    attack_counts = flow_y.sum(axis=1)
    normal_mask = attack_counts == 0
    all_attack_mask = attack_counts == flow_y.shape[1]
    mixed_mask = (attack_counts > 0) & (attack_counts < flow_y.shape[1])
    window_score = score.max(axis=1)
    window_pred = (score > threshold).any(axis=1).astype(np.int64)
    window_metrics = metric_dict(window_y, window_score, threshold)
    window_metrics["thresholded_accuracy"] = float(accuracy_score(window_y, window_pred))
    window_metrics["thresholded_f1"] = float(f1_score(window_y, window_pred, zero_division=0))
    return {
        "threshold": threshold,
        "threshold_selection": threshold_info,
        "flow_level": metric_dict(flow_y.reshape(-1), score.reshape(-1), threshold),
        "window_level": window_metrics,
        "normal_window_flow_level": masked_metrics(flow_y, score, normal_mask, threshold),
        "all_attack_window_flow_level": masked_metrics(flow_y, score, all_attack_mask, threshold),
        "mixed_window_flow_level": masked_metrics(flow_y, score, mixed_mask, threshold),
    }


def apply_overrides(config: dict, args: argparse.Namespace) -> None:
    if args.dataset is not None:
        config["data"]["dataset"] = args.dataset
    if args.input_csv is not None:
        config["data"]["input_csv"] = args.input_csv
    if args.max_rows is not None:
        config["data"]["max_rows"] = args.max_rows
    if args.max_windows is not None:
        config["data"]["max_windows"] = args.max_windows
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.diffusion_steps is not None:
        config["diffusion"]["num_steps"] = args.diffusion_steps
    if args.condition_setting is not None:
        flags = CONDITION_SETTINGS[args.condition_setting]
        config["condition"] = {"setting": args.condition_setting, **flags}
    if args.smoke:
        config["train"]["epochs"] = 1
        config["train"]["batch_size"] = min(int(config["train"]["batch_size"]), 16)
        config["train"]["valid_epoch_interval"] = 1
        config["data"]["max_rows"] = min(int(config["data"].get("max_rows") or 20000), 20000)
        config["data"]["max_windows"] = min(int(config["data"].get("max_windows") or 600), 600)
        config["diffusion"]["num_steps"] = min(int(config["diffusion"]["num_steps"]), 80)
        config["score"]["t_small"] = min(int(config["score"]["t_small"]), 16)
        config["score"]["t_big"] = min(int(config["score"]["t_big"]), 32)


def main(args):
    device = resolve_device(args.device)
    if args.torch_threads is not None and int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
        torch.set_num_interop_threads(max(1, int(args.torch_threads)))
    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    config_path = Path("config") / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    apply_overrides(config, args)
    config["model"]["is_unconditional"] = args.unconditional
    config["model"]["target_strategy"] = args.targetstrategy
    config["diffusion"]["adj_file"] = "iiot"
    config["seed"] = seed

    condition_name = config.get("condition", {}).get("setting", "A_E_U_full")
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    foldername = args.output_folder or f"./save/iiot_{config['data']['dataset']}_{condition_name}_{current_time}/"
    if not foldername.endswith("/"):
        foldername += "/"
    os.makedirs(foldername, exist_ok=True)
    print("model folder:", foldername)
    print(json.dumps(config, indent=4, ensure_ascii=False))
    with open(foldername + "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    train_loader, valid_loader, valid_eval_loader, test_loader, _, _, meta = get_dataloader(
        config,
        device=device,
        num_workers=args.num_workers,
    )
    config["iiot_meta"] = meta
    with open(foldername + "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    model = HFRCDiffIDS_IIoT(config, device, target_dim=meta["target_dim"], seq_len=meta["seq_len"]).to(device)
    loaded_model_folder = None
    if args.modelfolder == "":
        train(
            model,
            config["train"],
            train_loader,
            valid_loader=valid_loader if len(valid_loader) > 0 else None,
            foldername=foldername,
        )
    else:
        model_folder = Path(args.modelfolder)
        if not model_folder.is_absolute():
            model_folder = Path("./save") / model_folder
        loaded_model_folder = str(model_folder)
        model.load_state_dict(torch.load(model_folder / "model.pth", map_location=device))

    logging.basicConfig(filename=foldername + "/test_model.log", level=logging.DEBUG)
    score_cfg = config["score"]
    val_raw = collect_diffusionad_residuals(
        model,
        valid_eval_loader,
        int(score_cfg["t_small"]),
        int(score_cfg["t_big"]),
        float(score_cfg["guide_w"]),
    )
    test_raw = collect_diffusionad_residuals(
        model,
        test_loader,
        int(score_cfg["t_small"]),
        int(score_cfg["t_big"]),
        float(score_cfg["guide_w"]),
    )
    val_out, test_out = residuals_to_scores(
        val_raw,
        test_raw,
        str(score_cfg.get("aggregation", "mean")),
        int(score_cfg.get("topk", 5)),
        str(score_cfg.get("normalization", "none")),
    )
    method_results = {
        method: evaluate_method(
            method,
            val_out,
            test_out,
            str(score_cfg.get("threshold_metric", "f1")),
            float(score_cfg.get("min_recall", 0.0)),
        )
        for method in ["small", "big", "guided"]
    }
    main_method = str(score_cfg.get("main_method", "guided"))
    flow_y = test_out["flow_y"]
    attack_counts = flow_y.sum(axis=1)
    result = {
        "dataset": config["data"]["dataset"],
        "condition_setting": condition_name,
        "condition": config.get("condition", {}),
        "score_family": "HFRC-DiffIDS_norm_guided_one_step",
        "main_method": main_method,
        "main_result": method_results[main_method],
        "method_results": method_results,
        "diffusion_params": {
            "num_steps": int(config["diffusion"]["num_steps"]),
            "schedule": config["diffusion"]["schedule"],
            "beta_start": float(config["diffusion"]["beta_start"]),
            "beta_end": float(config["diffusion"]["beta_end"]),
            "t_small": int(score_cfg["t_small"]),
            "t_big": int(score_cfg["t_big"]),
            "guide_w": float(score_cfg["guide_w"]),
            "aggregation": str(score_cfg.get("aggregation", "mean")),
            "topk": int(score_cfg.get("topk", 5)),
            "normalization": str(score_cfg.get("normalization", "none")),
        },
        "iiot_meta": meta,
        "test_windows": int(len(test_out["window_y"])),
        "test_flows": int(flow_y.size),
        "test_attack_flow_ratio": float(flow_y.mean()),
        "test_window_type_ratio": {
            "all_normal": float((attack_counts == 0).mean()),
            "all_attack": float((attack_counts == flow_y.shape[1]).mean()),
            "mixed": float(((attack_counts > 0) & (attack_counts < flow_y.shape[1])).mean()),
        },
        "config_path": str(config_path),
        "model_folder": foldername,
        "loaded_model_folder": loaded_model_folder,
    }
    with open(foldername + "iiot_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    preds = {m: (test_out[m] > method_results[m]["threshold"]).astype(np.int64) for m in method_results}
    rows = []
    for i in range(flow_y.shape[0]):
        for j in range(flow_y.shape[1]):
            rows.append(
                {
                    "window_index": i,
                    "flow_position": j,
                    "y": int(flow_y[i, j]),
                    "score_small": float(test_out["small"][i, j]),
                    "score_big": float(test_out["big"][i, j]),
                    "score_guided": float(test_out["guided"][i, j]),
                    "pred_small": int(preds["small"][i, j]),
                    "pred_big": int(preds["big"][i, j]),
                    "pred_guided": int(preds["guided"][i, j]),
                    "window_y": int(test_out["window_y"][i]),
                }
            )
    pd.DataFrame(rows).to_csv(foldername + "iiot_flow_scores.csv", index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HFRC-DiffIDS for IIoT malicious-flow detection")
    parser.add_argument("--config", type=str, default="iiot.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--modelfolder", type=str, default="")
    parser.add_argument("--targetstrategy", type=str, default="random", choices=["hybrid", "random", "historical"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unconditional", action="store_true")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--diffusion-steps", type=int, default=None)
    parser.add_argument("--condition-setting", choices=list(CONDITION_SETTINGS), default=None)
    parser.add_argument("--output-folder", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=2)
    main(parser.parse_args())
