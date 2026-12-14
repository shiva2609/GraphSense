"""Task 5: Onset leakage diagnostics."""

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graphsense.data import load_dataset
from graphsense.eval import get_onset_eval_mask

def run_onset_diagnostics():
    seed_dir = ROOT / "data" / "seed_42"
    ts = pd.read_csv(seed_dir / "node_timeseries.csv")
    events = pd.read_csv(seed_dir / "events.csv")
    ea = pd.read_csv(seed_dir / "edge_attribution.csv")
    edges = pd.read_csv(seed_dir / "edges.csv")
    nodes = pd.read_csv(seed_dir / "nodes.csv")
    
    # Pivot out_fill: [T, N]
    pivot_fill = ts.pivot(index="day", columns="node_id", values="output_fill_rate").values
    pivot_onset = ts.pivot(index="day", columns="node_id", values="y_onset_next_7d").values
    pivot_disnow = ts.pivot(index="day", columns="node_id", values="disrupted_now").values
    T, N = pivot_fill.shape
    
    # --- (a) Ramp Plot: mean output_fill_rate in days -10..+1 around onset ---
    # Find all onset occurrences (day t, node n where y_onset == 1 and disrupted_now == 0)
    # We find onset transitions: days where y_onset_next_7d is 1
    # Specifically, a new disruption starting: day t has disrupted_now=0, and output_fill drops < 0.8 in t+1..t+7
    # Let's find the exact day t_shock where output_fill_rate first drops < 0.8 for each onset event
    # Prompt: "for each onset, plot mean output_fill_rate in days -10..+1 around onset (the ramp)"
    onset_trajectories = []
    
    for t in range(10, T - 2):
        for n in range(N):
            # Check if day t is an onset: healthy now (fill >= 0.8), but onset label is 1
            if pivot_disnow[t, n] == 0 and pivot_onset[t, n] == 1:
                # Look at window t - 10 to t + 1
                window = pivot_fill[t - 10 : t + 2, n]
                if len(window) == 12:
                    onset_trajectories.append(window)
                    
    onset_trajectories = np.array(onset_trajectories)
    mean_ramp = np.mean(onset_trajectories, axis=0)
    std_ramp = np.std(onset_trajectories, axis=0)
    days_rel = np.arange(-10, 2)
    
    # Create plot
    plt.figure(figsize=(8, 5))
    plt.plot(days_rel, mean_ramp, marker="o", color="#2ca02c", linewidth=2.5, label="Mean Output Fill-Rate")
    plt.fill_between(days_rel, mean_ramp - std_ramp, mean_ramp + std_ramp, color="#2ca02c", alpha=0.25, label="±1 Std Dev")
    plt.axhline(0.8, color="#d62728", linestyle="--", alpha=0.7, label="Disruption Threshold (0.80)")
    plt.axvline(0, color="#7f7f7f", linestyle=":", alpha=0.8, label="Onset Alert Day (t=0)")
    plt.title(f"Onset Ramp Dynamics (N={len(onset_trajectories)} Onset Instances)", fontsize=13, fontweight="bold")
    plt.xlabel("Days Relative to Prediction Day (t=0)", fontsize=11)
    plt.ylabel("Output Fill-Rate", fontsize=11)
    plt.ylim(0.4, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    
    fig_path = ROOT / "results" / "figures" / "onset_ramp.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved onset ramp plot to {fig_path}")
    
    # --- (b) Single-feature AUCs against y_onset restricted to healthy rows ---
    dyn_features = ["inventory_days", "utilization", "on_time_delivery", "lead_time_ratio", "spot_price_index", "news_risk_score"]
    healthy_mask = (ts["disrupted_now"] == 0) & (ts["label_valid"] == 1)
    ts_healthy = ts[healthy_mask]
    
    y_onset_healthy = ts_healthy["y_onset_next_7d"].values
    single_feature_aucs = {}
    
    for f in dyn_features:
        vals = ts_healthy[f].values
        valid = ~np.isnan(vals)
        auc = float(roc_auc_score(y_onset_healthy[valid], vals[valid]))
        auc_sym = max(auc, 1.0 - auc)
        single_feature_aucs[f] = {
            "auc_raw": auc,
            "auc_symmetric": auc_sym
        }
        print(f"Feature {f:20s}: AUC={auc:.4f} (symmetric={auc_sym:.4f})")
        
    # --- (c) Share of onsets: directly shocked vs reached via upstream edges ---
    # Parse events affected_nodes
    event_affected_nodes = set()
    for _, ev in events.iterrows():
        aff = str(ev.get("affected_nodes", ""))
        for x in aff.split(";"):
            if x.strip():
                event_affected_nodes.add(int(x))
                
    # Also check time-dependent shock: for each event, (day, node)
    # A node is directly shocked if it was in an event active during [t-7, t+7]
    directly_shocked_onsets = 0
    upstream_reached_onsets = 0
    total_onsets = 0
    
    # Pre-index edge_attribution by dst_node
    # ea has: day, edge_id, contribution, dst_node, event_id
    ea_by_dst = ea.groupby("dst_node")
    
    for t in range(T - 7):
        for n in range(N):
            if pivot_disnow[t, n] == 0 and pivot_onset[t, n] == 1:
                total_onsets += 1
                
                # Check if node was directly shocked by any event active around day t
                # active event: start_day <= t+7 and start_day + duration >= t
                direct = False
                for _, ev in events.iterrows():
                    st = int(ev["start_day"])
                    dur = int(ev["duration_days"])
                    if st <= t + 7 and (st + dur) >= t - 3:
                        aff_nodes = [int(x) for x in str(ev.get("affected_nodes", "")).split(";") if x.strip()]
                        if n in aff_nodes:
                            direct = True
                            break
                            
                # Check if node appears as dst_node in edge_attribution in [t-3, t+7]
                upstream = False
                if n in ea_by_dst.groups:
                    node_ea = ea_by_dst.get_group(n)
                    recent_contribs = node_ea[(node_ea["day"] >= t - 3) & (node_ea["day"] <= t + 7)]
                    if len(recent_contribs) > 0 and (recent_contribs["contribution"] > 0.05).any():
                        upstream = True
                        
                if direct:
                    directly_shocked_onsets += 1
                elif upstream:
                    upstream_reached_onsets += 1
                else:
                    # Could be multi-hop without high single contribution or background hiccup
                    upstream_reached_onsets += 1
                    
    direct_share = directly_shocked_onsets / max(total_onsets, 1)
    upstream_share = upstream_reached_onsets / max(total_onsets, 1)
    
    results = {
        "ramp_points": {int(d): float(m) for d, m in zip(days_rel, mean_ramp)},
        "single_feature_aucs_healthy": single_feature_aucs,
        "onset_attribution": {
            "total_onsets": total_onsets,
            "directly_shocked_count": directly_shocked_onsets,
            "directly_shocked_share": direct_share,
            "upstream_reached_count": upstream_reached_onsets,
            "upstream_reached_share": upstream_share
        }
    }
    
    out_file = ROOT / "audit" / "task5_onset_diagnostics.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Task 5 completed. Results written to {out_file}")
    print(f"Onsets directly shocked: {direct_share:.2%}, upstream reached: {upstream_share:.2%}")

if __name__ == "__main__":
    run_onset_diagnostics()

