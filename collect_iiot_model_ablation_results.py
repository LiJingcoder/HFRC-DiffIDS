from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from exe_iiot import CONDITION_SETTINGS
from run_iiot_ablation import DATASETS, flatten


ROOT = Path(__file__).resolve().parent


def load_summary(dataset: str, setting: str) -> dict:
    base = ROOT / "save" / "iiot_model_ablation" / dataset
    candidates = [base / f"eval_{setting}" / "iiot_eval_summary.json"]
    if setting == "A_E_U_full":
        candidates.append(base / "trained_A_E_U_full" / "iiot_eval_summary.json")

    for path in candidates:
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            if "trained_model_folder" not in summary:
                summary["trained_model_folder"] = str(base / "trained_A_E_U_full")
            return summary

    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Missing summary for {dataset}/{setting}; tried {tried}")


def collect(datasets: list[str], settings: list[str], allow_missing: bool) -> pd.DataFrame:
    rows = []
    missing = []
    for dataset in datasets:
        for setting in settings:
            try:
                summary = load_summary(dataset, setting)
            except FileNotFoundError as exc:
                if allow_missing:
                    missing.append(str(exc))
                    continue
                raise

            summary["trained_model_folder"] = summary.get(
                "trained_model_folder",
                str(ROOT / "save" / "iiot_model_ablation" / dataset / "trained_A_E_U_full"),
            )
            for method in ["small", "big", "guided"]:
                row = flatten(summary, method)
                row["trained_model_folder"] = summary["trained_model_folder"]
                rows.append(row)

    if missing:
        print("\n".join(missing))
    return pd.DataFrame(rows)


def _flow_score_path(dataset: str, setting: str) -> Path:
    base = ROOT / "save" / "iiot_model_ablation" / dataset
    if setting == "A_E_U_full":
        trained_scores = base / "trained_A_E_U_full" / "iiot_flow_scores.csv"
        if trained_scores.exists():
            return trained_scores
    return base / f"eval_{setting}" / "iiot_flow_scores.csv"


def _binary_counts(y_true: pd.Series, y_pred: pd.Series) -> dict[str, int]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def collect_flow_only_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        dataset = row["dataset"]
        setting = row["condition_setting"]
        method = row["method"]
        score_path = _flow_score_path(dataset, setting)
        scores = pd.read_csv(score_path)
        pred_col = f"pred_{method}"
        if pred_col not in scores:
            raise KeyError(f"Missing {pred_col} in {score_path}")

        counts = _binary_counts(scores["y"], scores[pred_col])
        tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
        accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        fpr = _safe_div(fp, fp + tn)
        tnr = _safe_div(tn, fp + tn)
        fnr = _safe_div(fn, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        rows.append(
            {
                "dataset": dataset,
                "condition_setting": setting,
                "method": method,
                "threshold": row["threshold"],
                "val_accuracy": row["val_accuracy"],
                "val_precision": row["val_precision"],
                "val_recall_tpr": row["val_recall"],
                "val_f1": row["val_f1"],
                "accuracy": accuracy,
                "precision": precision,
                "recall_tpr": recall,
                "fpr": fpr,
                "tnr": tnr,
                "fnr": fnr,
                "f1": f1,
                "auroc": row["flow_auroc"],
                "aupr": row["flow_aupr"],
                **counts,
                "test_flows": int(tp + fp + tn + fn),
                "test_attack_flow_ratio": row["test_attack_flow_ratio"],
            }
        )
    return pd.DataFrame(rows)


def _format_metric(value: float) -> str:
    return f"{float(value):.4f}"


def _table_line(values: list[str]) -> str:
    return "| " + " | ".join(values) + " |"


def update_readme_results(flow_only: pd.DataFrame) -> None:
    readme_path = ROOT / "README_CN.md"
    if not readme_path.exists():
        return

    dataset_order = list(DATASETS)
    setting_order = ["no_A_no_E_no_U", "A_E_U_full"]
    method_order = ["small", "big", "guided"]

    def sort_metrics(data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        data["dataset"] = pd.Categorical(data["dataset"], categories=dataset_order, ordered=True)
        data["condition_setting"] = pd.Categorical(
            data["condition_setting"],
            categories=setting_order,
            ordered=True,
        )
        if "method" in data:
            data["method"] = pd.Categorical(data["method"], categories=method_order, ordered=True)
            return data.sort_values(["dataset", "condition_setting", "method"])
        return data.sort_values(["dataset", "condition_setting"])

    metric_cols = ["accuracy", "precision", "recall_tpr", "fpr", "tnr", "fnr", "f1", "auroc", "aupr"]

    guided = sort_metrics(flow_only[flow_only["method"].eq("guided")])
    guided_lines = [
        _table_line([str(row["dataset"]), str(row["condition_setting"]), *[_format_metric(row[col]) for col in metric_cols]])
        for _, row in guided.iterrows()
    ]

    best = guided.sort_values(["dataset", "f1"]).groupby("dataset", observed=False).tail(1)
    best = sort_metrics(best)
    best_lines = [
        _table_line([str(row["dataset"]), str(row["condition_setting"]), *[_format_metric(row[col]) for col in metric_cols]])
        for _, row in best.iterrows()
    ]

    full_cols = [
        "dataset",
        "condition_setting",
        "method",
        "threshold",
        "val_accuracy",
        "val_precision",
        "val_recall_tpr",
        "val_f1",
        "accuracy",
        "precision",
        "recall_tpr",
        "fpr",
        "tnr",
        "fnr",
        "f1",
        "auroc",
        "aupr",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    full_lines = []
    for _, row in sort_metrics(flow_only).iterrows():
        values = []
        for col in full_cols:
            if col in {"dataset", "condition_setting", "method"}:
                values.append(str(row[col]))
            elif col in {"tp", "fp", "tn", "fn"}:
                values.append(str(int(row[col])))
            else:
                values.append(_format_metric(row[col]))
        full_lines.append(_table_line(values))

    section = (
        "## 当前正式结果概览\n\n"
        "本节记录当前 `results/iiot_model_ablation/hfrc_diffids_model_ablation_flow_only_metrics.csv` 中保存的正式 flow-level 实验结果，只保留每条 flow 的二分类指标。\n\n"
        "指标说明：`TPR` 等价于 `Recall`，表示异常样本被正确检出的比例；`FPR` 表示正常样本被误报为异常的比例；`TNR=1-FPR`，`FNR=1-TPR`。\n\n"
        "### Guided 主结果\n\n"
        "`guided` 是当前论文实验的主异常分数。下面给出 5 个数据集在两种条件设置下的 flow-level 主结果：\n\n"
        "| 数据集 | 条件 | Acc | Prec | TPR | FPR | TNR | FNR | F1 | AUROC | AUPR |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(guided_lines)
        + "\n\n"
        "### 每个数据集的最佳 Guided 条件\n\n"
        "| 数据集 | 最佳条件 | Acc | Prec | TPR | FPR | TNR | FNR | F1 | AUROC | AUPR |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(best_lines)
        + "\n\n"
        "### 完整 Flow-Level 指标表\n\n"
        "下面是当前正式保存的全部 flow-level 指标结果：5 个数据集 × 2 种条件 × 3 种异常分数，共 30 行。\n\n"
        "| 数据集 | 条件 | 分数 | 阈值 | Val Acc | Val Prec | Val TPR | Val F1 | Acc | Prec | TPR | FPR | TNR | FNR | F1 | AUROC | AUPR | TP | FP | TN | FN |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(full_lines)
        + "\n\n"
    )

    text = readme_path.read_text(encoding="utf-8")
    start = text.index("## 当前正式结果概览")
    end = text.index("Flow-level 结果文件位于：", start)
    readme_path.write_text(text[:start] + section + text[end:], encoding="utf-8")


def write_outputs(df: pd.DataFrame) -> None:
    result_dir = ROOT / "results" / "iiot_model_ablation"
    result_dir.mkdir(parents=True, exist_ok=True)

    csv_path = result_dir / "hfrc_diffids_model_ablation_summary.csv"
    json_path = result_dir / "hfrc_diffids_model_ablation_summary.json"
    md_path = result_dir / "hfrc_diffids_model_ablation_summary.md"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")

    guided = df[df["method"].eq("guided")]
    metric_cols = ["flow_accuracy", "flow_precision", "flow_recall", "flow_f1", "flow_auroc", "flow_aupr"]
    guided[["dataset", "condition_setting", *metric_cols]].to_csv(
        result_dir / "hfrc_diffids_model_ablation_guided_metrics.csv",
        index=False,
    )
    guided.pivot(index="dataset", columns="condition_setting", values="flow_f1").to_csv(
        result_dir / "hfrc_diffids_model_ablation_guided_flow_f1_pivot.csv"
    )
    df.pivot_table(index=["dataset", "condition_setting"], columns="method", values="flow_f1").to_csv(
        result_dir / "hfrc_diffids_model_ablation_flow_f1_by_score.csv"
    )

    flow_only = collect_flow_only_metrics(df)
    flow_csv_path = result_dir / "hfrc_diffids_model_ablation_flow_only_metrics.csv"
    flow_json_path = result_dir / "hfrc_diffids_model_ablation_flow_only_metrics.json"
    flow_md_path = result_dir / "hfrc_diffids_model_ablation_flow_only_metrics.md"
    flow_only.to_csv(flow_csv_path, index=False)
    flow_json_path.write_text(
        json.dumps(flow_only.to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    flow_md_path.write_text(flow_only.to_markdown(index=False), encoding="utf-8")
    update_readme_results(flow_only)

    print(f"Saved: {csv_path}")
    print(f"Saved: {flow_csv_path}")
    print(f"Rows: {len(df)}")
    print("\nGuided flow F1 pivot:")
    print(guided.pivot(index="dataset", columns="condition_setting", values="flow_f1").round(4).to_string())
    print("\nBest guided condition per dataset:")
    best = guided.sort_values(["dataset", "flow_f1"]).groupby("dataset").tail(1)
    print(best[["dataset", "condition_setting", "flow_f1", "flow_auroc", "flow_aupr"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect saved HFRC-DiffIDS model-ablation results")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--settings", nargs="+", default=list(CONDITION_SETTINGS))
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    df = collect(args.datasets, args.settings, args.allow_missing)
    write_outputs(df)


if __name__ == "__main__":
    main()
