"""Task 1: Extended E1 (20 label shuffles per seed) and E3 (time-shift) for seeds 42, 43, 44."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graphsense.baselines import XGBoostBaseline
from graphsense.data import load_dataset
from graphsense.features import build_tabular_splits

SEEDS = [42, 43, 44]
N_SHUFFLES = 20


def run_e1_e3():
    results = {"E1_shuffled": {}, "E3_timeshift": {}}

    for seed in SEEDS:
        print(f"--- Running Seed {seed} ---")
        seed_dir = ROOT / "data" / f"seed_{seed}"
        data = load_dataset(seed_dir)
        tab = build_tabular_splits(data, feature_set="node_only")

        X_tr = tab["train"]["X"]
        y_tr_orig = tab["train"]["y_disrupt"]
        X_va = tab["val"]["X"]
        y_va = tab["val"]["y_disrupt"]
        X_te = tab["test"]["X"]
        y_te = tab["test"]["y_disrupt"]

        prevalence_te = float(np.mean(y_te))
        prevalence_tr = float(np.mean(y_tr_orig))

        # E1: 20 shuffles
        shuffled_aucs = []
        for s_idx in range(N_SHUFFLES):
            rng = np.random.default_rng(seed * 1000 + s_idx)
            y_tr_shuffled = y_tr_orig.copy()
            rng.shuffle(y_tr_shuffled)

            model = XGBoostBaseline(random_state=42 + s_idx, n_jobs=1)
            model.fit_and_tune(X_tr, y_tr_shuffled, X_va, y_va)
            p_te = model.predict_proba(X_te)[:, 1]
            auc = float(average_precision_score(y_te, p_te))
            shuffled_aucs.append(auc)

        results["E1_shuffled"][f"seed_{seed}"] = {
            "test_prevalence": prevalence_te,
            "train_prevalence": prevalence_tr,
            "mean_pr_auc": float(np.mean(shuffled_aucs)),
            "std_pr_auc": float(np.std(shuffled_aucs, ddof=1)),
            "max_pr_auc": float(np.max(shuffled_aucs)),
            "min_pr_auc": float(np.min(shuffled_aucs)),
            "raw_scores": shuffled_aucs,
        }
        print(
            f"Seed {seed} E1: Prev={prevalence_te:.4f}, Mean={np.mean(shuffled_aucs):.4f} +/- {np.std(shuffled_aucs, ddof=1):.4f}, Max={np.max(shuffled_aucs):.4f}"
        )

        # E3: Time-shift (+7 days)
        x_dyn = data.x_dyn.cpu().numpy()
        T, N, F = x_dyn.shape
        H = 7
        x_dyn_shifted = np.zeros_like(x_dyn)
        for t in range(T):
            x_dyn_shifted[t] = x_dyn[min(t + H, T - 1)]

        data_shifted = type(data)()
        for k in data.keys():
            setattr(data_shifted, k, getattr(data, k))
        import torch

        data_shifted.x_dyn = torch.from_numpy(x_dyn_shifted).float()

        tab_shifted = build_tabular_splits(data_shifted, feature_set="node_only")
        m_shifted = XGBoostBaseline(random_state=42, n_jobs=1)
        m_shifted.fit_and_tune(
            tab_shifted["train"]["X"],
            tab_shifted["train"]["y_disrupt"],
            tab_shifted["val"]["X"],
            tab_shifted["val"]["y_disrupt"],
        )
        p_shifted = m_shifted.predict_proba(tab_shifted["test"]["X"])[:, 1]
        auc_shifted = float(average_precision_score(tab_shifted["test"]["y_disrupt"], p_shifted))

        results["E3_timeshift"][f"seed_{seed}"] = {
            "test_prevalence": prevalence_te,
            "shifted_pr_auc": auc_shifted,
        }
        print(f"Seed {seed} E3 (+7d shift): PR-AUC={auc_shifted:.4f} (test prev={prevalence_te:.4f})")

    out_file = ROOT / "audit" / "task1_e1_e3_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_file}")


if __name__ == "__main__":
    run_e1_e3()

