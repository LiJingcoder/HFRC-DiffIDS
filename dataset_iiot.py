from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


DIFFIDS_ROOT = Path("/Users/lijing/Desktop/论文实验/Diffusion-IDS-IIoT")
sys.path.insert(0, str(DIFFIDS_ROOT))
try:
    from data.flow_parser import fit_transform_flows, infer_schema, read_flows, read_iot23  # noqa: E402
    from data.stcg_builder import build_stcg  # noqa: E402
finally:
    try:
        sys.path.remove(str(DIFFIDS_ROOT))
    except ValueError:
        pass


SPLIT_TO_ID = {"train": 0, "valid": 1, "test": 2}


def _ratio_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    keys = ["normal", "all_attack", "mixed"]
    raw = {k: max(0.0, float(ratios.get(k, 0.0))) for k in keys}
    denom = sum(raw.values()) or 1.0
    counts = {k: int(total * raw[k] / denom) for k in keys}
    remainder = total - sum(counts.values())
    order = sorted(keys, key=lambda k: raw[k], reverse=True)
    for i in range(remainder):
        counts[order[i % len(order)]] += 1
    return counts


def _cache_path(data_cfg: dict) -> Path:
    cache_dir = Path(data_cfg.get("cache_dir", "./data/iiot_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    def ratio_tag(prefix: str, ratios: dict[str, float] | None) -> str:
        ratios = ratios or {}
        parts = []
        for key in ["normal", "all_attack", "mixed"]:
            value = float(ratios.get(key, 0.0))
            parts.append(f"{key}{value:.2f}".replace(".", "p"))
        return prefix + "-" + "_".join(parts)

    attack_tag = "atk" + "-".join(str(int(v)) for v in data_cfg.get("attack_flows_per_window", [1, 2]))
    tag = (
        f"{data_cfg['dataset']}_rows{data_cfg.get('max_rows')}_"
        f"w{data_cfg.get('window_size', 8)}_mw{data_cfg.get('max_windows', 'na')}_"
        f"disc{int(bool(data_cfg.get('include_discrete', True)))}_"
        f"{ratio_tag('train', data_cfg.get('train_window_ratios'))}_"
        f"{ratio_tag('eval', data_cfg.get('eval_window_ratios'))}_"
        f"{attack_tag}_stcg1.npz"
    )
    return cache_dir / tag


def _read_dataframe(data_cfg: dict) -> pd.DataFrame:
    if data_cfg["dataset"].lower() == "iot23":
        return read_iot23(data_cfg["input_csv"], data_cfg.get("max_rows"))
    return read_flows(
        data_cfg["input_csv"],
        data_cfg.get("max_rows"),
        balanced_label_col=data_cfg.get("balanced_label_col"),
        rows_per_label=data_cfg.get("rows_per_label"),
    )


def _build_index_windows(labels: np.ndarray, data_cfg: dict, seed: int) -> tuple[list[np.ndarray], list[int], list[str]]:
    rng = np.random.default_rng(seed)
    n = len(labels)
    w = int(data_cfg.get("window_size", 8))
    stride = int(data_cfg.get("stride", 4))
    val_ratio = float(data_cfg.get("val_ratio", 0.2))
    test_ratio = float(data_cfg.get("test_ratio", 0.2))
    train_end = int(n * (1.0 - val_ratio - test_ratio))
    val_end = int(n * (1.0 - test_ratio))

    if data_cfg.get("window_mode", "ratio_composed") != "ratio_composed":
        starts = list(range(0, max(n - w + 1, 0), stride))
        windows = [np.arange(start, start + w) for start in starts]
        split_ids = []
        types = []
        for idx in windows:
            center = int(idx[0])
            split_ids.append(0 if center < train_end else 1 if center < val_end else 2)
            attack_count = int(labels[idx].sum())
            types.append("all_normal" if attack_count == 0 else "all_attack" if attack_count == w else "mixed")
        return windows, split_ids, types

    max_windows = int(data_cfg.get("max_windows", 12000))
    split_sizes = {
        "train": int(max_windows * (1.0 - val_ratio - test_ratio)),
        "valid": int(max_windows * val_ratio),
    }
    split_sizes["test"] = max_windows - split_sizes["train"] - split_sizes["valid"]
    split_ranges = {
        "train": np.arange(0, train_end),
        "valid": np.arange(train_end, val_end),
        "test": np.arange(val_end, n),
    }
    train_ratios = data_cfg.get("train_window_ratios", {"normal": 1.0, "all_attack": 0.0, "mixed": 0.0})
    eval_ratios = data_cfg.get("eval_window_ratios", {"normal": 0.3, "all_attack": 0.6, "mixed": 0.1})
    attack_k_choices = data_cfg.get("attack_flows_per_window", [1, 2])

    windows: list[np.ndarray] = []
    split_ids: list[int] = []
    types: list[str] = []
    for split_name, pool in split_ranges.items():
        normal_pool = pool[labels[pool] == 0]
        attack_pool = pool[labels[pool] == 1]
        ratios = train_ratios if split_name == "train" else eval_ratios
        counts = _ratio_counts(split_sizes[split_name], ratios)
        for _ in range(counts["normal"]):
            if len(normal_pool) == 0:
                continue
            idx = rng.choice(normal_pool, size=w, replace=len(normal_pool) < w)
            windows.append(np.sort(idx))
            split_ids.append(SPLIT_TO_ID[split_name])
            types.append("all_normal")
        for _ in range(counts["all_attack"]):
            if len(attack_pool) == 0:
                continue
            idx = rng.choice(attack_pool, size=w, replace=len(attack_pool) < w)
            windows.append(np.sort(idx))
            split_ids.append(SPLIT_TO_ID[split_name])
            types.append("all_attack")
        for _ in range(counts["mixed"]):
            if len(normal_pool) == 0 or len(attack_pool) == 0 or w <= 1:
                continue
            k = int(rng.choice(attack_k_choices))
            k = max(1, min(k, w - 1, len(attack_pool)))
            normal_idx = rng.choice(normal_pool, size=w - k, replace=len(normal_pool) < (w - k))
            attack_idx = rng.choice(attack_pool, size=k, replace=len(attack_pool) < k)
            windows.append(np.sort(np.concatenate([normal_idx, attack_idx])))
            split_ids.append(SPLIT_TO_ID[split_name])
            types.append(f"mixed_{k}_attack")

    order = rng.permutation(len(windows))
    return [windows[i] for i in order], [split_ids[i] for i in order], [types[i] for i in order]


def _condition_matrix(
    adj: np.ndarray,
    edge: np.ndarray,
    aux: np.ndarray,
    feature_dim: int,
    condition_cfg: dict,
) -> np.ndarray:
    win_size = adj.shape[0]
    cond = np.zeros((win_size, feature_dim), dtype=np.float32)
    cursor = 0

    def put(block: np.ndarray) -> None:
        nonlocal cursor
        if cursor >= feature_dim:
            return
        block = block.astype(np.float32)
        width = min(block.shape[1], feature_dim - cursor)
        cond[:, cursor : cursor + width] = block[:, :width]
        cursor += width

    if condition_cfg.get("use_A", True):
        put(adj)
    if condition_cfg.get("use_E", True):
        put(edge.mean(axis=1))
    if condition_cfg.get("use_U", True):
        put(aux)
    return cond.T


def make_iiot_cache(config: dict) -> Path:
    data_cfg = config["data"]
    path = _cache_path(data_cfg)
    if path.exists():
        return path

    df = _read_dataframe(data_cfg)
    schema = infer_schema(df, data_cfg["dataset"])
    labels_raw = df[schema.label_col].fillna("UNK").astype(str).to_numpy()
    normal_values = {str(v) for v in data_cfg.get("normal_label_values", [0, "0", "Normal", "BENIGN"])}
    labels = np.where(np.isin(labels_raw, list(normal_values)), 0, 1).astype(np.int64)
    train_end = int(len(df) * (1.0 - float(data_cfg.get("val_ratio", 0.2)) - float(data_cfg.get("test_ratio", 0.2))))
    train_normal_mask = (np.arange(len(df)) < train_end) & (labels == 0)
    if not np.any(train_normal_mask):
        train_normal_mask = labels == 0

    x_cont, labels, discrete, meta = fit_transform_flows(df, schema, train_normal_mask, labels_override=labels)
    feature_parts = [x_cont]
    feature_cols = list(meta["continuous_cols"])
    if data_cfg.get("include_discrete", True) and len(meta["discrete_cols"]) > 0:
        disc_mat = np.stack([discrete[c] for c in meta["discrete_cols"]], axis=1).astype(np.float32)
        denom = np.asarray([max(meta["vocab_sizes"][c] - 1, 1) for c in meta["discrete_cols"]], dtype=np.float32)
        feature_parts.append(disc_mat / denom)
        feature_cols.extend([f"disc:{c}" for c in meta["discrete_cols"]])
    x_feat = np.concatenate(feature_parts, axis=1).astype(np.float32)

    windows, split_ids, window_types = _build_index_windows(labels, data_cfg, int(config.get("seed", 42)))
    if not windows:
        raise ValueError("No IIoT windows were built. Check label values and window settings.")

    observed, y, flow_y, adj_all, edge_all, aux_all = [], [], [], [], [], []
    for idx in windows:
        observed.append(x_feat[idx].T)
        flow_labels = labels[idx].astype(np.int64)
        flow_y.append(flow_labels)
        y.append(int(flow_labels.max()))
        a, e, u = build_stcg(meta["time"], meta["src"], meta["dst"], discrete, idx)
        adj_all.append(a)
        edge_all.append(e)
        aux_all.append(u)

    arrays = {
        "observed_data": np.stack(observed).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "flow_y": np.stack(flow_y).astype(np.int64),
        "adj": np.stack(adj_all).astype(np.float32),
        "edge": np.stack(edge_all).astype(np.float32),
        "aux": np.stack(aux_all).astype(np.float32),
        "split": np.asarray(split_ids, dtype=np.int64),
        "window_type": np.asarray(window_types),
        "feature_cols": np.asarray(feature_cols),
        "continuous_cols": np.asarray(meta["continuous_cols"]),
        "discrete_cols": np.asarray(meta["discrete_cols"]),
    }
    np.savez_compressed(path, **arrays)
    return path


class IIoTDataset(Dataset):
    def __init__(
        self,
        cache_path: str | Path,
        mode: str,
        normal_only: bool = False,
        use_guide: bool = True,
        condition_cfg: dict | None = None,
    ):
        z = np.load(cache_path, allow_pickle=True)
        split_id = SPLIT_TO_ID[mode]
        indices = np.where(z["split"] == split_id)[0]
        if normal_only:
            y = z["y"]
            indices = indices[y[indices] == 0]
        self.observed_data = z["observed_data"][indices].astype(np.float32)
        self.y = z["y"][indices].astype(np.int64)
        self.flow_y = z["flow_y"][indices].astype(np.int64)
        self.adj = z["adj"][indices].astype(np.float32)
        self.edge = z["edge"][indices].astype(np.float32)
        self.aux = z["aux"][indices].astype(np.float32)
        self.window_type = z["window_type"][indices].astype(str)
        self.use_guide = use_guide
        self.condition_cfg = condition_cfg or {"use_A": True, "use_E": True, "use_U": True}
        self.eval_length = self.observed_data.shape[1]
        self.target_dim = self.observed_data.shape[2]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> dict:
        data = self.observed_data[idx]
        observed_mask = np.ones_like(data, dtype=np.float32)
        cond_mask = np.zeros_like(data, dtype=np.float32)
        item = {
            "observed_data": data,
            "observed_mask": observed_mask,
            "gt_mask": cond_mask,
            "hist_mask": observed_mask,
            "timepoints": np.arange(self.eval_length, dtype=np.float32),
            "cut_length": np.asarray(0, dtype=np.int64),
            "cond_mask": cond_mask,
            "label": np.asarray(self.y[idx], dtype=np.int64),
            "flow_y": self.flow_y[idx],
            "adj": self.adj[idx],
            "edge": self.edge[idx],
            "aux": self.aux[idx],
            "window_type": self.window_type[idx],
        }
        if self.use_guide:
            item["coeffs"] = _condition_matrix(
                self.adj[idx],
                self.edge[idx],
                self.aux[idx],
                data.shape[0],
                self.condition_cfg,
            )
        return item


def get_dataloader(config: dict, device: str, num_workers: int = 0):
    cache_path = make_iiot_cache(config)
    batch_size = int(config["train"]["batch_size"])
    eval_batch_size = int(config.get("eval", {}).get("batch_size", batch_size))
    use_guide = bool(config["model"].get("use_guide", True))
    condition_cfg = config.get("condition", {"use_A": True, "use_E": True, "use_U": True})

    train_set = IIoTDataset(cache_path, "train", normal_only=True, use_guide=use_guide, condition_cfg=condition_cfg)
    valid_set = IIoTDataset(cache_path, "valid", normal_only=True, use_guide=use_guide, condition_cfg=condition_cfg)
    valid_eval_set = IIoTDataset(cache_path, "valid", normal_only=False, use_guide=use_guide, condition_cfg=condition_cfg)
    test_set = IIoTDataset(cache_path, "test", normal_only=False, use_guide=use_guide, condition_cfg=condition_cfg)

    train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=eval_batch_size, num_workers=num_workers, shuffle=False)
    valid_eval_loader = DataLoader(valid_eval_set, batch_size=eval_batch_size, num_workers=num_workers, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=eval_batch_size, num_workers=num_workers, shuffle=False)
    meta = {
        "cache_path": str(cache_path),
        "target_dim": int(train_set.target_dim),
        "seq_len": int(train_set.eval_length),
        "train_windows": len(train_set),
        "valid_normal_windows": len(valid_set),
        "valid_windows": len(valid_eval_set),
        "test_windows": len(test_set),
        "condition": {
            "use_A": bool(condition_cfg.get("use_A", True)),
            "use_E": bool(condition_cfg.get("use_E", True)),
            "use_U": bool(condition_cfg.get("use_U", True)),
        },
    }
    scaler = torch.ones(train_set.target_dim, device=device)
    mean_scaler = torch.zeros(train_set.target_dim, device=device)
    return train_loader, valid_loader, valid_eval_loader, test_loader, scaler, mean_scaler, meta
