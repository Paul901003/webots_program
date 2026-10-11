# GBM(與 GNN 同切分)11 欄

產生腳本 `gbm_scenecv.py`  日期 2026-10-11

```json
{
  "script": "gbm_scenecv.py",
  "when": "2026-10-11T06:59:16",
  "feats_file": "pair_feats_pooled.csv",
  "n_feats": 11,
  "feats": [
    "span_frac",
    "nest_or",
    "nest_dir",
    "cont_med",
    "covis",
    "div_min",
    "div_max",
    "nvox_min",
    "nvox_max",
    "nvox_ratio",
    "bnd_njump_deg"
  ],
  "folds": 5,
  "seed": 0,
  "val_frac": 0.1,
  "max_trees": 1500,
  "step": 25,
  "hp": {
    "learning_rate": 0.06,
    "max_depth": 4,
    "random_state": 0,
    "early_stopping": false,
    "warm_start": true
  },
  "chosen": [
    {
      "fold": 0,
      "n_trees": 600,
      "val_loss": 0.115208
    },
    {
      "fold": 1,
      "n_trees": 650,
      "val_loss": 0.10198
    },
    {
      "fold": 2,
      "n_trees": 525,
      "val_loss": 0.104126
    },
    {
      "fold": 3,
      "n_trees": 775,
      "val_loss": 0.111211
    },
    {
      "fold": 4,
      "n_trees": 725,
      "val_loss": 0.10234
    }
  ],
  "oof_auc": 0.973725,
  "split": "外層 GroupKFold(5, groups=scene);內層 rng(seed*1000+fold) 按場景抽 10% —— 與 srp/stage5_gnn/train.py:182-186 一字相同"
}
```
