# HFRC-DiffIDS Malicious Flow Detection

HFRC-DiffIDS is an IIoT malicious-flow detection project built around Heterogeneous Flow Relational Context (A/E/U) conditioning and a conditional diffusion denoising backbone. The repository focuses on training diffusion models on IIoT traffic windows and evaluating DiffusionAD-inspired anomaly scores for binary flow classification.

For the detailed Chinese project guide, module map, and file-by-file explanation, see [README_CN.md](README_CN.md).

## Dataset Placement

This project does not store the raw traffic datasets in the repository. Keep the raw datasets under the shared experiment directory and let the YAML files point to them through `data.input_csv`.

Default expected layout:

```text
/Users/lijing/Desktop/论文实验/
├── TON-IoT/
│   └── total.csv
├── CIC_IOT_Dataset2023/
│   └── MERGED_CSV/
│       └── Merged*.csv
├── CICIDS-2017/
│   └── *.csv
├── CSE-CICIDS-2018-improved/
│   └── *.csv
└── IOT-23/
    └── iot_23_datasets_small.tar.gz
```

Dataset configuration summary:

| Dataset key | Raw data path used by config | Label field | Normal labels |
|---|---|---|---|
| `ton_iot` | `/Users/lijing/Desktop/论文实验/TON-IoT/total.csv` | `label` | `0`, `N`, `Normal`, `BENIGN`, `Benign` |
| `cic_iot_2023` | `/Users/lijing/Desktop/论文实验/CIC_IOT_Dataset2023/MERGED_CSV/Merged*.csv` | `Label` | `BENIGN`, `benign`, `0` |
| `cicids_2017` | `/Users/lijing/Desktop/论文实验/CICIDS-2017/*.csv` | `label` | `0`, `N`, `BENIGN`, `Benign` |
| `cse_cicids_2018` | `/Users/lijing/Desktop/论文实验/CSE-CICIDS-2018-improved/*.csv` | `Label` | `BENIGN`, `Benign`, `0` |
| `iot23` | `/Users/lijing/Desktop/论文实验/IOT-23/iot_23_datasets_small.tar.gz` | parsed from Zeek files | `Benign`, `BENIGN`, `benign` |

If your raw data is stored somewhere else, update both condition YAML files for the corresponding dataset:

```text
config/iiot_model_ablation/<dataset>/A_E_U_full.yaml
config/iiot_model_ablation/<dataset>/no_A_no_E_no_U.yaml
```

Change `data.input_csv` to the new file path or glob pattern. If you move the generated cache location, also update `data.cache_dir`; otherwise the code will create and reuse cache files under the configured cache directory.

## Main Workflow

Train one full-condition model per dataset, then evaluate the two final A/E/U comparison settings on the same trained model:

```bash
python run_iiot_model_ablation.py \
  --datasets ton_iot cic_iot_2023 cicids_2017 cse_cicids_2018 iot23 \
  --settings no_A_no_E_no_U A_E_U_full \
  --epochs 4 \
  --max-rows 60000 \
  --max-windows 1200 \
  --batch-size 64 \
  --eval-batch-size 128 \
  --diffusion-steps 1000 \
  --t-small 200 \
  --t-big 400 \
  --device cpu \
  --num-workers 0 \
  --skip-existing
```

Collect saved results:

```bash
python collect_iiot_model_ablation_results.py
```

## Important Outputs

- `save/iiot_model_ablation/`: trained models and per-condition evaluation summaries.
- `results/iiot_model_ablation/hfrc_diffids_model_ablation_summary.csv`: full table for all datasets, the two condition settings, and the three anomaly scores.
- `results/iiot_model_ablation/hfrc_diffids_model_ablation_flow_f1_by_score.csv`: flow-level F1 comparison for `small`, `big`, and `guided` scores.
- `results/iiot_model_ablation/hfrc_diffids_model_ablation_guided_metrics.csv`: guided-score metrics for the A/E/U ablation table.
