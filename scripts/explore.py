"""Exploratory data analysis and visualization for GraphSense supply chain datasets.

Generates five figures saved to results/figures/:
1. network_by_tier.png: Supply chain graph arranged by tier (RM -> CS -> MF -> DC -> RT).
2. degree_distribution.png: In-degree and out-degree distributions.
3. single_source_share.png: Single-sourced vs multi-sourced customer share across echelons.
4. node_timeseries_event.png: Observed dynamic metrics and disruption onset during an event.
5. disruption_propagation.png: Propagation of disruption across tiers with attributing edges.

Also computes and prints comprehensive class balance and graph topology statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from graphsense.data import get_split_day_indices, load_dataset, load_raw_tensors_and_meta
from graphsense.utils import get_project_root, set_seed


def plot_network_by_tier(nodes: pd.DataFrame, edges: pd.DataFrame, out_path: Path) -> None:
    """Plot the supply chain network arranged hierarchically by echelon."""
    plt.figure(figsize=(14, 8), dpi=200)

    echelons = ["raw_material", "component_supplier", "manufacturer", "distribution_center", "retailer"]
    ech_labels = ["Raw Material\n(RM)", "Component Supplier\n(CS)", "Manufacturer\n(MF)", "Distribution Center\n(DC)", "Retailer\n(RT)"]
    palette = ["#2b5c8f", "#3c8d76", "#d9822b", "#b83b5e", "#6a2c70"]

    # Assign positions: x is echelon (0..4), y is evenly spaced within echelon
    pos: Dict[int, Tuple[float, float]] = {}
    for ech_idx, ech_name in enumerate(echelons):
        ech_nodes = nodes[nodes.echelon == ech_idx].sort_values("node_id")
        n_nodes = len(ech_nodes)
        y_coords = np.linspace(-1.0, 1.0, n_nodes) if n_nodes > 1 else np.array([0.0])
        for (_, row), y in zip(ech_nodes.iterrows(), y_coords):
            pos[int(row.node_id)] = (float(ech_idx), float(y))

    ax = plt.gca()

    # Draw directed edges with alpha
    for _, edge in edges.iterrows():
        src, dst = int(edge.src), int(edge.dst)
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        is_single = bool(edge.is_single_source)
        color = "#e63946" if is_single else "#888888"
        alpha = 0.4 if is_single else 0.2
        lw = 1.0 if is_single else 0.6
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=lw,
                alpha=alpha,
                shrinkA=6,
                shrinkB=6,
                mutation_scale=8,
            ),
        )

    # Draw nodes
    for ech_idx, (ech_name, col) in enumerate(zip(echelons, palette)):
        ech_nodes = nodes[nodes.echelon == ech_idx]
        xs = [pos[int(nid)][0] for nid in ech_nodes.node_id]
        ys = [pos[int(nid)][1] for nid in ech_nodes.node_id]
        sizes = 40 + 80 * (ech_nodes.criticality.values if "criticality" in ech_nodes else np.ones(len(xs)))
        ax.scatter(xs, ys, s=sizes, c=col, edgecolors="white", linewidth=0.8, zorder=5, label=ech_labels[ech_idx])

    ax.set_xticks(range(len(echelons)))
    ax.set_xticklabels(ech_labels, fontsize=11, fontweight="bold")
    ax.set_yticks([])
    ax.set_title("GraphSense: Multi-Echelon Supply Chain Topology (Supplier $\\to$ Customer)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-1.15, 1.15)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # Legend for single-source edges
    edge_legend = [
        mpatches.Patch(color="#e63946", label="Single-source dependency"),
        mpatches.Patch(color="#888888", label="Multi-source dependency"),
    ]
    ax.legend(handles=edge_legend, loc="upper right", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_degree_distribution(nodes: pd.DataFrame, edges: pd.DataFrame, out_path: Path) -> None:
    """Plot in-degree, out-degree, and echelon degree distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=200)

    in_deg = nodes.in_degree.values
    out_deg = nodes.out_degree.values
    non_raw_in = nodes[nodes.echelon > 0].in_degree.values

    # 1. In-Degree Distribution (Non-raw echelons)
    bins_in = np.arange(0.5, non_raw_in.max() + 1.5, 1.0)
    axes[0].hist(non_raw_in, bins=bins_in, color="#2b5c8f", edgecolor="black", rwidth=0.8, density=True)
    axes[0].set_title(f"Customer In-Degree (Non-Raw)\nMean: {non_raw_in.mean():.2f} suppliers", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Number of Suppliers (In-Degree)", fontsize=10)
    axes[0].set_ylabel("Fraction of Nodes", fontsize=10)
    axes[0].set_xticks(range(1, int(non_raw_in.max()) + 1))
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # 2. Out-Degree Distribution (Non-retail echelons)
    non_retail_out = nodes[nodes.echelon < 4].out_degree.values
    bins_out = np.arange(0.5, non_retail_out.max() + 1.5, 1.0)
    axes[1].hist(non_retail_out, bins=bins_out, color="#3c8d76", edgecolor="black", rwidth=0.8, density=True)
    axes[1].set_title(f"Supplier Out-Degree (Non-Retail)\nMean: {non_retail_out.mean():.2f} customers", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Number of Customers (Out-Degree)", fontsize=10)
    axes[1].set_ylabel("Fraction of Nodes", fontsize=10)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # 3. Average In-Degree by Echelon
    ech_names = ["Component", "Manufacturer", "Distribution Ctr", "Retailer"]
    ech_means = [nodes[nodes.echelon == k].in_degree.mean() for k in range(1, 5)]
    axes[2].bar(ech_names, ech_means, color="#d9822b", edgecolor="black", width=0.55)
    axes[2].set_title("Average In-Degree by Customer Echelon", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Average Suppliers per Node", fontsize=10)
    axes[2].set_ylim(0, max(ech_means) * 1.25)
    for i, v in enumerate(ech_means):
        axes[2].text(i, v + 0.05, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10)
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    plt.suptitle("GraphSense Supply Chain Degree Analysis", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_single_source_share(edges: pd.DataFrame, nodes: pd.DataFrame, out_path: Path) -> None:
    """Plot single-sourcing vulnerability across customer echelons."""
    # Determine for each customer node whether it has exactly 1 supplier
    in_counts = edges.groupby("dst").size().to_dict()
    customer_nodes = nodes[nodes.echelon > 0].copy()
    customer_nodes["is_single"] = customer_nodes.node_id.map(lambda nid: in_counts.get(nid, 0) == 1)

    echelons = [
        (1, "Component\nSupplier"),
        (2, "Manufacturer"),
        (3, "Distribution\nCenter"),
        (4, "Retailer"),
    ]

    tier_names = [name for _, name in echelons] + ["Overall"]
    shares = [customer_nodes[customer_nodes.echelon == k].is_single.mean() * 100 for k, _ in echelons]
    shares.append(customer_nodes.is_single.mean() * 100)

    plt.figure(figsize=(9, 5), dpi=200)
    colors = ["#2b5c8f", "#3c8d76", "#d9822b", "#b83b5e", "#6a2c70"]
    bars = plt.bar(tier_names, shares, color=colors, edgecolor="black", width=0.5)

    plt.title("Single-Sourced Dependency Share by Customer Tier\n(Bottleneck Vulnerability in Supply Chain)", fontsize=12, fontweight="bold", pad=12)
    plt.ylabel("Percentage of Single-Sourced Nodes (%)", fontsize=10)
    plt.ylim(0, max(shares) * 1.25)
    plt.grid(axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, shares):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_node_timeseries_event(ts: pd.DataFrame, events: pd.DataFrame, out_path: Path) -> None:
    """Plot example node time series during a disruption shock and recovery."""
    # Pick the most severe natural disaster or labor strike with duration > 10
    cand_events = events[(events.duration_days >= 8) & (events.severity >= 0.7)]
    event = cand_events.iloc[0] if len(cand_events) > 0 else events.iloc[0]

    epi_nid = int(event.epicenter_node)
    t0 = int(event.start_day)
    dur = int(event.duration_days)
    win_start = max(0, t0 - 7)
    win_end = min(ts.day.max(), t0 + dur + 14)

    # Subset timeseries for epicenter
    node_ts = ts[(ts.node_id == epi_nid) & (ts.day >= win_start) & (ts.day <= win_end)].sort_values("day")

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, dpi=200)

    days = node_ts.day.values

    # 1. Output fill rate and Disruption Threshold
    axes[0].plot(days, node_ts.output_fill_rate, "o-", color="#e63946", lw=2, ms=4, label="Output Fill Rate")
    axes[0].axhline(0.8, color="black", linestyle="--", lw=1.2, label="Disruption Threshold (0.80)")
    axes[0].set_ylabel("Fill Rate", fontsize=10)
    axes[0].set_ylim(-0.05, 1.1)
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # 2. Inventory Days Cover
    axes[1].plot(days, node_ts.inventory_days, "s-", color="#2b5c8f", lw=2, ms=4, label="Inventory Cover (Days)")
    axes[1].set_ylabel("Cover (Days)", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    # 3. Lead Time Ratio and News Risk
    axes[2].plot(days, node_ts.lead_time_ratio, "^-", color="#d9822b", lw=2, ms=4, label="Lead Time Ratio")
    axes[2].set_ylabel("Lead Time Ratio", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=9)
    axes[2].grid(True, linestyle=":", alpha=0.6)

    # 4. Target Labels (Disrupt Next 7d vs Onset Next 7d)
    axes[3].step(days, node_ts.y_disrupt_next_7d, where="mid", color="#b83b5e", lw=2, label="y_disrupt_next_7d (Binary)")
    axes[3].step(days, node_ts.y_onset_next_7d, where="mid", color="#6a2c70", lw=2, linestyle="--", label="y_onset_next_7d (Lead Spike)")
    axes[3].set_ylabel("Labels", fontsize=10)
    axes[3].set_ylim(-0.1, 1.25)
    axes[3].set_yticks([0, 1])
    axes[3].legend(loc="upper left", fontsize=9)
    axes[3].grid(True, linestyle=":", alpha=0.6)
    axes[3].set_xlabel("Simulation Day", fontsize=11)

    # Shade the event active window
    for ax in axes:
        ax.axvspan(t0, t0 + dur, color="#ffb703", alpha=0.25, label="Active Event Window" if ax == axes[0] else "")

    plt.suptitle(
        f"Dynamic Signals during Event {event.event_id} ({event.event_type.replace('_', ' ').title()})\n"
        f"Epicenter Node: {event.epicenter_name} (Node {epi_nid}, Country: {event.country}) | Start Day {t0}, Dur {dur}d, Sev {event.severity:.2f}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_disruption_propagation(
    events: pd.DataFrame,
    edge_attrib: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    ts: pd.DataFrame,
    out_path: Path,
) -> None:
    """Trace and visualize the propagation of an event across tiers with attributing edges."""
    # Find an event that caused downstream attribution rows
    attrib_events = []
    for _, ev in events.iterrows():
        t0 = ev.start_day
        t1 = ev.start_day + ev.duration_days + 15
        sub = edge_attrib[(edge_attrib.day >= t0) & (edge_attrib.day <= t1)]
        if len(sub) > 0 and (sub.dst_disrupted == 1).any():
            attrib_events.append((ev, len(sub)))

    if not attrib_events:
        # Fallback to the event with most attribution rows
        ev = events.iloc[0]
    else:
        # Pick the event with substantial propagation
        attrib_events.sort(key=lambda x: x[1], reverse=True)
        ev = attrib_events[0][0]

    t0 = int(ev.start_day)
    t1 = int(ev.start_day + ev.duration_days + 20)
    epi_nid = int(ev.epicenter_node)

    # Extract all attributing edges during this window
    ea_sub = edge_attrib[(edge_attrib.day >= t0) & (edge_attrib.day <= t1)]
    involved_edge_ids = ea_sub.edge_id.unique()
    involved_edges = edges[edges.edge_id.isin(involved_edge_ids)].copy()

    # Identify upstream and downstream nodes in the chain
    dst_nodes = involved_edges.dst.unique()
    src_nodes = involved_edges.src.unique()
    chain_nodes = np.unique(np.concatenate([[epi_nid], src_nodes, dst_nodes]))

    # Plot fill rates for nodes in this propagation cascade
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(13, 9), dpi=200, gridspec_kw={"height_ratios": [1.5, 1]})

    # Select representative nodes across tiers
    sample_nodes = [epi_nid]
    for k in range(1, 5):
        k_nodes = [n for n in chain_nodes if nodes.loc[n, "echelon"] == k]
        if k_nodes:
            sample_nodes.append(k_nodes[0])

    palette = ["#e63946", "#2b5c8f", "#3c8d76", "#d9822b", "#6a2c70"]
    for i, nid in enumerate(sample_nodes[:5]):
        sub_ts = ts[(ts.node_id == nid) & (ts.day >= t0 - 3) & (ts.day <= t1)].sort_values("day")
        n_name = nodes.loc[nid, "name"]
        n_type = nodes.loc[nid, "node_type"]
        ax_top.plot(sub_ts.day, sub_ts.output_fill_rate, "o-", lw=2, ms=3, color=palette[i % len(palette)], label=f"{n_name} ({n_type})")

    ax_top.axhline(0.8, color="black", linestyle="--", alpha=0.7, label="Threshold 0.80")
    ax_top.axvspan(t0, t0 + ev.duration_days, color="#ffb703", alpha=0.2, label="Epicenter Event Duration")
    ax_top.set_title(f"Propagation Dynamics: Output Fill Rate Cascading Downstream\nEvent {ev.event_id} ({ev.event_type}) starting at {ev.epicenter_name} (Day {t0})", fontsize=11, fontweight="bold")
    ax_top.set_ylabel("Output Fill Rate", fontsize=10)
    ax_top.set_ylim(-0.05, 1.05)
    ax_top.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax_top.grid(True, linestyle=":", alpha=0.5)

    # Bottom: Edge Attribution Contribution Timeline
    top_edges = ea_sub.groupby("edge_id").contribution.sum().nlargest(4).index
    for edge_id in top_edges:
        edge_row = edges[edges.edge_id == edge_id].iloc[0]
        src_name = nodes.loc[edge_row.src, "name"]
        dst_name = nodes.loc[edge_row.dst, "name"]
        ea_edge = ea_sub[ea_sub.edge_id == edge_id].sort_values("day")
        ax_bottom.plot(
            ea_edge.day,
            ea_edge.contribution,
            "s--",
            lw=1.8,
            ms=4,
            label=f"Edge {edge_id}: {src_name} $\\to$ {dst_name} (weight={edge_row.dependency_weight:.2f}, lag={edge_row.lag_days}d)",
        )

    ax_bottom.set_title("Ground-Truth Edge Attribution Contributions Over Time (for GNN XAI Evaluation)", fontsize=11, fontweight="bold")
    ax_bottom.set_xlabel("Simulation Day", fontsize=10)
    ax_bottom.set_ylabel("Attribution Contribution", fontsize=10)
    ax_bottom.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax_bottom.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def compute_and_print_summary(data_dir: Path) -> Dict[str, Any]:
    """Compute and print formal statistics for repo summary and paper deliverables."""
    data = load_dataset(data_dir, purge_boundary_leakage=True)
    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    events = pd.read_csv(data_dir / "events.csv")
    ts = pd.read_csv(data_dir / "node_timeseries.csv")

    t_dim, n_dim, f_dim = data.x_dyn.shape
    e_dim = data.edge_index.shape[1]

    # Topological metrics
    single_source_pct = (edges.groupby("dst").size() == 1).mean() * 100
    avg_in_deg_non_raw = edges.groupby("dst").size().mean()

    # Class balance per split (with boundary purging)
    day_indices = data.day_indices
    tr_days = day_indices["train"]
    va_days = day_indices["val"]
    te_days = day_indices["test"]

    y_disrupt = data.y_disrupt.cpu().numpy()
    y_onset = data.y_onset.cpu().numpy()

    # Rates
    tr_disrupt = float(y_disrupt[tr_days].mean())
    tr_onset = float(y_onset[tr_days].mean())

    va_disrupt = float(y_disrupt[va_days].mean())
    va_onset = float(y_onset[va_days].mean())

    te_disrupt = float(y_disrupt[te_days].mean())
    te_onset = float(y_onset[te_days].mean())

    print("\n" + "=" * 78)
    print(f"GRAPHSENSE DATASET SUMMARY & PAPER METRICS ({data_dir.name})")
    print("=" * 78)
    print(f"Graph Structure:")
    print(f"  Nodes (N):                     {n_dim}")
    print(f"  Edges (E):                     {e_dim}")
    print(f"  Simulation Days (T):           {t_dim}")
    print(f"  Disruption Events:             {len(events)}")
    print(f"  Single-Sourced Buyers:         {single_source_pct:.1f}%")
    print(f"  Avg In-Degree (Non-Raw Tiers): {avg_in_deg_non_raw:.2f}")
    print(f"  Missingness Rate (x_dyn):      {data.imputation_stats['missing_rate']*100:.2f}%")
    print("-" * 78)
    print("Temporal Splits (Purged boundary leakage, H=7 days):")
    print(f"  Train Days: {len(tr_days):3d} [{tr_days[0]}..{tr_days[-1]}] (Purged {len(day_indices['purged_train_leakage'])} boundary days)")
    print(f"  Val Days:   {len(va_days):3d} [{va_days[0]}..{va_days[-1]}] (Purged {len(day_indices['purged_val_leakage'])} boundary days)")
    print(f"  Test Days:  {len(te_days):3d} [{te_days[0]}..{te_days[-1]}] (Purged {len(day_indices['purged_test_unlabeled'])} unlabelled days)")
    print("-" * 78)
    print("Class Balance per Split:")
    print(f"  Train Split (N={len(tr_days)*n_dim:,} node-days):")
    print(f"    P(y_disrupt_next_7d = 1): {tr_disrupt * 100:6.2f}% ({int(y_disrupt[tr_days].sum()):,} positive)")
    print(f"    P(y_onset_next_7d = 1):   {tr_onset * 100:6.2f}% ({int(y_onset[tr_days].sum()):,} positive)  <-- HIGHLY IMBALANCED")
    print(f"  Val Split (N={len(va_days)*n_dim:,} node-days):")
    print(f"    P(y_disrupt_next_7d = 1): {va_disrupt * 100:6.2f}% ({int(y_disrupt[va_days].sum()):,} positive)")
    print(f"    P(y_onset_next_7d = 1):   {va_onset * 100:6.2f}% ({int(y_onset[va_days].sum()):,} positive)  <-- HIGHLY IMBALANCED")
    print(f"  Test Split (N={len(te_days)*n_dim:,} node-days):")
    print(f"    P(y_disrupt_next_7d = 1): {te_disrupt * 100:6.2f}% ({int(y_disrupt[te_days].sum()):,} positive)")
    print(f"    P(y_onset_next_7d = 1):   {te_onset * 100:6.2f}% ({int(y_onset[te_days].sum()):,} positive)  <-- HIGHLY IMBALANCED")
    print("=" * 78 + "\n")

    return {
        "nodes": n_dim,
        "edges": e_dim,
        "days": t_dim,
        "events": len(events),
        "single_source_pct": single_source_pct,
        "avg_in_degree": avg_in_deg_non_raw,
        "train_disrupt": tr_disrupt,
        "train_onset": tr_onset,
        "val_disrupt": va_disrupt,
        "val_onset": va_onset,
        "test_disrupt": te_disrupt,
        "test_onset": te_onset,
    }


def main():
    parser = argparse.ArgumentParser(description="GraphSense Exploratory Analysis")
    parser.add_argument("--data_dir", type=str, default="data/seed_42", help="Path to seed data directory")
    parser.add_argument("--out_dir", type=str, default="results/figures", help="Output directory for plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    root = get_project_root()
    data_dir = (root / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    out_dir = (root / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "nodes.csv").exists():
        raise FileNotFoundError(f"Cannot find dataset in {data_dir}. Run scripts/make_data.sh first.")

    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    events = pd.read_csv(data_dir / "events.csv")
    ts = pd.read_csv(data_dir / "node_timeseries.csv")
    edge_attrib = pd.read_csv(data_dir / "edge_attribution.csv")

    print(f"Generating exploratory figures in {out_dir}...")
    plot_network_by_tier(nodes, edges, out_dir / "network_by_tier.png")
    plot_degree_distribution(nodes, edges, out_dir / "degree_distribution.png")
    plot_single_source_share(edges, nodes, out_dir / "single_source_share.png")
    plot_node_timeseries_event(ts, events, out_dir / "node_timeseries_event.png")
    plot_disruption_propagation(events, edge_attrib, nodes, edges, ts, out_dir / "disruption_propagation.png")

    compute_and_print_summary(data_dir)


if __name__ == "__main__":
    main()

