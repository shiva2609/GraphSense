#!/usr/bin/env python3
"""
GraphSense - synthetic supply-chain disruption dataset generator v2.

VERSION 2 CHANGELOG (v1 output is byte-identical for the same seed when --version v1):
  v2.a  Reporting lag: on_time_delivery and utilization are observed with a
        per-node random lag of 1 or 2 days (drawn once per seed per node).
        This breaks their near-perfect correlation with current fill rate.
  v2.b  Higher observation noise: default obs_noise raised from 0.05 to 0.15.
  v2.c  Market-level spot_price_index: instead of reflecting each node's own
        fill rate, the signal is a shared aggregate shortfall over all nodes in
        the same echelon group, making it a market/sector indicator rather than
        a node-level readout.

All other generator logic (graph topology, simulation physics, labels, splits,
news, edge_attribution) is unchanged from v1.

Outputs (in --out_dir):
  nodes.csv             static node attributes
  edges.csv             directed supplier -> customer edges with attributes
  node_timeseries.csv   one row per (day, node): observed features + labels + split
  events.csv            ground-truth disruption events
  news.csv              synthetic news for the LLM module (with ground truth flags)
  edge_attribution.csv  ground-truth edge contributions to propagation (for XAI eval)
  graph_tensors.npz     ready-to-load arrays for PyTorch Geometric / DGL
  meta.json             feature names, shapes
  config.json           all arguments used (reproducibility)

Usage:
  python generate_synthetic_supply_chain_v2.py --out_dir data_v2/seed_42 --seed 42
  python generate_synthetic_supply_chain_v2.py --version v1 --out_dir data/seed_42 --seed 42
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Static configuration
# --------------------------------------------------------------------------- #
ECHELONS = ["raw_material", "component_supplier", "manufacturer",
            "distribution_center", "retailer"]
PREFIX = ["RM", "CS", "MF", "DC", "RT"]

COUNTRIES = {  # name: (lat, lon, region)
    "China": (34.0, 108.0, "Asia"), "India": (21.0, 78.0, "Asia"),
    "Vietnam": (14.5, 108.0, "Asia"), "Taiwan": (23.7, 121.0, "Asia"),
    "Germany": (51.0, 10.0, "Europe"), "Netherlands": (52.2, 5.3, "Europe"),
    "Turkey": (39.0, 35.0, "Europe"), "USA": (39.0, -98.0, "N.America"),
    "Mexico": (23.0, -102.0, "N.America"), "Brazil": (-10.0, -52.0, "S.America"),
}
COUNTRY_NAMES = list(COUNTRIES)

# probability of an echelon's node being in each country (same order as COUNTRY_NAMES)
ECH_COUNTRY_P = {
    0: [.25, .15, .10, .02, .05, .03, .08, .10, .07, .15],
    1: [.30, .10, .15, .15, .08, .03, .05, .07, .05, .02],
    2: [.30, .12, .12, .08, .10, .03, .05, .10, .07, .03],
    3: [.10, .12, .03, .02, .15, .12, .05, .25, .10, .06],
    4: [.05, .15, .00, .00, .20, .10, .05, .30, .10, .05],
}
# lognormal(mu, sigma) capacity in units/day; mean target inventory cover in days
ECH_PARAMS = {
    0: dict(cap=(9.0, 0.5), inv=20), 1: dict(cap=(8.0, 0.5), inv=15),
    2: dict(cap=(7.5, 0.4), inv=10), 3: dict(cap=(7.0, 0.4), inv=7),
    4: dict(cap=(6.0, 0.5), inv=5),
}

# p: relative frequency; scope: how the event spreads; radius: km (regional);
# sev: severity (fraction of capacity lost); dur: days; early: P(early-warning news)
EVENT_TYPES = {
    "natural_disaster":    dict(p=.25, scope="regional", radius=(300, 1200), sev=(.5, 1.0), dur=(5, 30),   early=.50),
    "port_congestion":     dict(p=.15, scope="regional", radius=(200, 700),  sev=(.2, .5),  dur=(10, 40),  early=.30),
    "labor_strike":        dict(p=.20, scope="node",     radius=(0, 0),      sev=(.4, 1.0), dur=(3, 20),   early=.60),
    "geopolitical":        dict(p=.15, scope="country",  radius=(0, 0),      sev=(.2, .7),  dur=(30, 120), early=.50),
    "cyberattack":         dict(p=.10, scope="node",     radius=(0, 0),      sev=(.6, 1.0), dur=(2, 14),   early=.05),
    "supplier_bankruptcy": dict(p=.15, scope="node",     radius=(0, 0),      sev=(1.0, 1.0), dur=(60, 150), early=.20),
}

NEWS = {
    "natural_disaster": {
        "warning": "Authorities warn of severe weather approaching {country}; {entity} on alert",
        "onset": "Severe storm and flooding disrupt operations near {entity} in {country}",
        "recovery": "{entity} in {country} begins restoring operations after the disaster",
        "rumor": "Unconfirmed reports of storm damage near {entity} in {country}"},
    "port_congestion": {
        "warning": "Port backlogs building in {country}; carriers warn of delays for {entity}",
        "onset": "Severe port congestion in {country} delays shipments from {entity}",
        "recovery": "Port congestion near {entity} in {country} eases as backlog clears",
        "rumor": "Unverified reports of port delays affecting {entity} in {country}"},
    "labor_strike": {
        "warning": "Union at {entity} in {country} threatens strike action",
        "onset": "Workers at {entity} in {country} walk out; production halted",
        "recovery": "Strike at {entity} in {country} ends; output ramping back up",
        "rumor": "Rumours of a looming strike at {entity} in {country}"},
    "geopolitical": {
        "warning": "New trade restrictions under discussion in {country}; {entity} exposed",
        "onset": "Export curbs in {country} hit suppliers including {entity}",
        "recovery": "Trade restrictions in {country} partly lifted; {entity} resumes shipments",
        "rumor": "Speculation about sanctions affecting {entity} in {country}"},
    "cyberattack": {
        "warning": "Researchers flag threat campaign targeting firms like {entity}",
        "onset": "Cyberattack takes systems offline at {entity} in {country}",
        "recovery": "{entity} restores systems after cyber incident",
        "rumor": "Unconfirmed reports of a data breach at {entity} in {country}"},
    "supplier_bankruptcy": {
        "warning": "Credit agencies downgrade {entity} in {country}; liquidity concerns grow",
        "onset": "{entity} in {country} files for insolvency; deliveries suspended",
        "recovery": "Customers of {entity} in {country} secure alternate supply after insolvency",
        "rumor": "Reports of financial trouble at {entity} in {country}"},
}
NOISE_HEADLINES = [
    "{entity} in {country} reports quarterly results in line with expectations",
    "{entity} announces routine maintenance schedule in {country}",
    "{entity} signs new partnership agreement in {country}",
    "Industry outlook for {country} remains stable, analysts say",
]
BODY = {
    "warning": "Early indications suggest possible supply delays involving {entity} ({country}) in the coming days.",
    "onset": "{entity} ({country}) reports reduced output. Downstream customers may face shortages and longer lead times.",
    "recovery": "Operations at {entity} ({country}) are gradually returning to normal, although backlogs are expected to persist.",
    "rumor": "The claim could not be independently verified and no official statement has been issued by {entity} ({country}).",
    "noise": "The development is not expected to materially affect supply flows involving {entity} ({country}).",
}
SENT = {"warning": (-.5, -.2), "onset": (-.9, -.4), "recovery": (-.2, .3),
        "rumor": (-.7, -.2), "noise": (-.15, .3)}
REL = {"warning": (.6, 1.0), "onset": (.6, 1.0), "recovery": (.6, 1.0),
       "rumor": (.2, .6), "noise": (.5, 1.0)}

DYN_FEATURES = ["inventory_days", "utilization", "on_time_delivery",
                "lead_time_ratio", "spot_price_index", "news_risk_score"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("graph structure")
    g.add_argument("--n_nodes", type=int, nargs=5, default=[30, 50, 20, 15, 25],
                   metavar=("RAW", "COMP", "MFG", "DC", "RETAIL"),
                   help="nodes per echelon (raw, component, manufacturer, DC, retailer)")
    g.add_argument("--max_suppliers", type=int, default=3, help="max suppliers per node")
    g.add_argument("--single_source_prob", type=float, default=0.3,
                   help="P(a node has exactly one supplier)")
    g.add_argument("--dirichlet_alpha", type=float, default=2.0,
                   help="dependency-weight concentration (low = one dominant supplier)")
    g.add_argument("--locality_km", type=float, default=4000.0,
                   help="distance scale for supplier choice (small = regional sourcing)")
    g.add_argument("--lead_time_scale", type=float, default=1.0,
                   help="multiplier on lead times when converting to simulation lag")
    d = ap.add_argument_group("simulation")
    d.add_argument("--n_days", type=int, default=365)
    d.add_argument("--n_events", type=int, default=30)
    d.add_argument("--warmup", type=int, default=20, help="event-free days at start")
    d.add_argument("--ramp_days", type=int, default=2, help="days for a shock to reach full effect")
    d.add_argument("--recovery_halflife", type=float, default=5.0, help="days; post-event decay")
    d.add_argument("--spot_buy_frac", type=float, default=0.2,
                   help="fraction of input shortfall covered by spot-market buying")
    d.add_argument("--replenish_rate", type=float, default=0.5,
                   help="inventory days restored per day when inputs are normal")
    d.add_argument("--background_rate", type=float, default=0.002,
                   help="per node-day probability of a minor random hiccup")
    d.add_argument("--attrib_threshold", type=float, default=0.05,
                   help="min contribution to log in edge_attribution.csv")
    o = ap.add_argument_group("observations & labels")
    o.add_argument("--obs_noise", type=float, default=0.05, help="observation noise std (v1 default=0.05; v2 default=0.15, see --version)")
    o.add_argument("--missing_rate", type=float, default=0.02, help="P(feature value is NaN)")
    o.add_argument("--horizon", type=int, default=7, help="prediction horizon H (days)")
    o.add_argument("--disruption_threshold", type=float, default=0.8,
                   help="a node is disrupted when output fill-rate < threshold")
    o.add_argument("--train_frac", type=float, default=0.6)
    o.add_argument("--val_frac", type=float, default=0.2)
    n = ap.add_argument_group("news (for the LLM module)")
    n.add_argument("--news_coverage", type=float, default=0.85, help="P(an event gets any coverage)")
    n.add_argument("--mean_articles", type=float, default=4.0, help="mean articles per covered event")
    ap.add_argument("--version", choices=["v1", "v2"], default="v2",
                    help="Generator version: v1=original (byte-identical to v1 generator); "
                         "v2=reporting lag + higher noise + market spot price (default)")
    n.add_argument("--early_lead_max", type=int, default=5, help="max days a warning precedes onset")
    n.add_argument("--news_lag_max", type=int, default=2, help="max days onset news lags the event")
    n.add_argument("--false_rumor_ratio", type=float, default=0.5, help="rumours per real event")
    n.add_argument("--noise_articles_per_week", type=float, default=6.0)
    ap.add_argument("--start_date", default="2024-01-01")
    ap.add_argument("--out_dir", default="graphsense_synth")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if any(n <= 0 for n in args.n_nodes):
        ap.error("--n_nodes must all be positive")
    if args.n_days <= args.warmup + args.horizon + 5:
        ap.error("--n_days too small for warmup + horizon")
    if not (0 < args.train_frac < 1 and 0 < args.val_frac < 1
            and args.train_frac + args.val_frac < 1):
        ap.error("train_frac + val_frac must be < 1")
    return args


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #
def build_nodes(args, rng):
    rows, nid = [], 0
    for k, n in enumerate(args.n_nodes):
        p = np.array(ECH_COUNTRY_P[k], dtype=float)
        p /= p.sum()
        for j in range(n):
            c = COUNTRY_NAMES[rng.choice(len(COUNTRY_NAMES), p=p)]
            lat0, lon0, region = COUNTRIES[c]
            cap_mu, cap_sd = ECH_PARAMS[k]["cap"]
            inv_mean = ECH_PARAMS[k]["inv"]
            rows.append(dict(
                node_id=nid, name=f"{PREFIX[k]}_{j + 1:03d}", echelon=k,
                node_type=ECHELONS[k], country=c, region=region,
                lat=round(float(np.clip(lat0 + rng.normal(0, 2.5), -85, 85)), 3),
                lon=round(float(lon0 + rng.normal(0, 2.5)), 3),
                capacity=round(float(rng.lognormal(cap_mu, cap_sd)), 1),
                target_inventory_days=round(float(max(1.0, rng.normal(inv_mean, inv_mean * .25))), 1),
                resilience=round(float(rng.beta(2, 3)), 3),
                financial_health=round(float(rng.beta(5, 2)), 3),
                base_reliability=round(float(rng.beta(8, 1.5)), 3),
                base_utilization=round(float(rng.uniform(.6, .85)), 3)))
            nid += 1
    return pd.DataFrame(rows)


def build_edges(nodes, args, rng):
    ech = nodes.echelon.values
    lat, lon = nodes.lat.values, nodes.lon.values
    src, dst, w = [], [], []
    for k in range(1, len(ECHELONS)):
        sup, cus = np.where(ech == k - 1)[0], np.where(ech == k)[0]
        used = set()
        for v in cus:
            d = haversine(lat[v], lon[v], lat[sup], lon[sup])
            p = np.exp(-d / args.locality_km)
            p /= p.sum()
            if rng.random() < args.single_source_prob or args.max_suppliers < 2:
                m = 1
            else:
                m = int(rng.integers(2, args.max_suppliers + 1))
            m = min(m, len(sup))
            chosen = rng.choice(sup, size=m, replace=False, p=p)
            ws = rng.dirichlet([args.dirichlet_alpha] * m) if m > 1 else np.array([1.0])
            for s, wt in zip(chosen, ws):
                src.append(int(s)); dst.append(int(v)); w.append(float(wt)); used.add(int(s))
        for s in sup:  # no orphan suppliers: give them a small customer share
            if int(s) not in used:
                src.append(int(s)); dst.append(int(rng.choice(cus))); w.append(0.15)
    e = pd.DataFrame(dict(src=src, dst=dst, w=w))
    e["dependency_weight"] = e.w / e.groupby("dst").w.transform("sum")  # sums to 1 per customer
    e = e.drop(columns="w")
    e["distance_km"] = haversine(lat[e.src], lon[e.src], lat[e.dst], lon[e.dst]).round(1)

    modes, lead = [], []
    for dist in e.distance_km.values:
        if dist < 800:
            m = "road"
        elif dist < 3000:
            m = "rail" if rng.random() < .4 else "road"
        else:
            m = "sea" if rng.random() < .75 else "air"
        base = {"road": dist / 600 + 1, "rail": dist / 500 + 2,
                "sea": dist / 450 + 5, "air": dist / 6000 + 1}[m]
        modes.append(m)
        lead.append(max(1.0, base * float(rng.lognormal(0, .1))))
    e["transport_mode"] = modes
    e["lead_time_days"] = np.round(lead, 1)
    e["lag_days"] = np.maximum(1, np.round(e.lead_time_days * args.lead_time_scale)).astype(int)
    e["is_single_source"] = (e.groupby("dst").src.transform("count") == 1).astype(int)
    e["contract_type"] = rng.choice(["long_term", "spot", "framework"], size=len(e), p=[.5, .2, .3])
    e.insert(0, "edge_id", np.arange(len(e)))
    return e[["edge_id", "src", "dst", "distance_km", "transport_mode", "lead_time_days",
              "lag_days", "dependency_weight", "is_single_source", "contract_type"]]


# --------------------------------------------------------------------------- #
# Events and shocks
# --------------------------------------------------------------------------- #
def build_events(nodes, port_dep, args, rng):
    N = len(nodes)
    lat, lon = nodes.lat.values, nodes.lon.values
    names = list(EVENT_TYPES)
    p = np.array([EVENT_TYPES[n]["p"] for n in names], dtype=float)
    p /= p.sum()
    events = []
    for eid in range(args.n_events):
        et = names[rng.choice(len(names), p=p)]
        cfg = EVENT_TYPES[et]
        if et == "supplier_bankruptcy":   # financially weak nodes fail more often
            wgt = (1 - nodes.financial_health.values) + .05
            epi = int(rng.choice(N, p=wgt / wgt.sum()))
        elif et == "port_congestion" and port_dep.any():
            epi = int(rng.choice(np.where(port_dep)[0]))
        else:
            epi = int(rng.integers(N))
        start = int(rng.integers(args.warmup, args.n_days - 3))
        dur = int(rng.integers(cfg["dur"][0], cfg["dur"][1] + 1))
        sev = float(rng.uniform(*cfg["sev"]))
        radius = 0.0
        if cfg["scope"] == "node":
            idx, w = np.array([epi]), np.array([1.0])
        elif cfg["scope"] == "country":
            idx = np.where(nodes.country.values == nodes.country.values[epi])[0]
            w = rng.uniform(.6, 1.0, len(idx))
        else:
            radius = float(rng.uniform(*cfg["radius"]))
            wall = np.exp(-(haversine(lat[epi], lon[epi], lat, lon) / radius) ** 2)
            if et == "port_congestion":
                wall = wall * port_dep
            idx = np.where(wall > .05)[0]
            w = wall[idx]
            if len(idx) == 0:
                idx, w = np.array([epi]), np.array([1.0])
        events.append(dict(
            event_id=eid, event_type=et, epicenter_node=epi,
            epicenter_name=nodes.name[epi], country=nodes.country[epi],
            start_day=start, duration_days=dur, severity=round(sev, 3),
            radius_km=round(radius, 1), n_affected=len(idx),
            affected_nodes=";".join(map(str, idx)), _idx=idx, _w=w))
    return events


def build_own_shock(nodes, events, args, rng):
    """own capacity loss [N, T] from events + minor background hiccups.

    Returns:
        own_shock: [N, T] fractional capacity loss per node per day.
        node_day_event: [N, T] int array; dominant event_id affecting each (node, day),
            or -1 when dominated by background noise or no event. Used to tag
            edge_attribution.csv rows with the initiating event_id.
    """
    N, T = len(nodes), args.n_days
    res = nodes.resilience.values
    keep = np.ones((N, T))
    # Track per-node-per-day the event contributing the largest shock magnitude
    event_shock_max = np.zeros((N, T))          # max shock contribution seen so far
    node_day_event = np.full((N, T), -1, dtype=np.int32)
    t = np.arange(T)
    for ev in events:
        t0, d = ev["start_day"], ev["duration_days"]
        ramp = np.clip((t - t0 + 1) / max(args.ramp_days, 1), 0, 1)
        prof = np.zeros(T)
        during = (t >= t0) & (t < t0 + d)
        prof[during] = ramp[during]
        after = t >= t0 + d
        prof[after] = np.exp(-np.log(2) * (t[after] - (t0 + d - 1)) / args.recovery_halflife)
        for i, wi in zip(ev["_idx"], ev["_w"]):
            shock = ev["severity"] * wi * (1 - .5 * res[i]) * prof
            clipped = np.clip(shock, 0, 1)
            keep[i] *= (1 - clipped)
            # Tag days where this event dominates (largest shock so far)
            dominates = clipped > event_shock_max[i]
            event_shock_max[i, dominates] = clipped[dominates]
            node_day_event[i, dominates] = int(ev["event_id"])
    hic = rng.random((N, T)) < args.background_rate
    for i, tt in zip(*np.where(hic)):
        keep[i, tt:tt + int(rng.integers(1, 4))] *= (1 - rng.uniform(.05, .3))
    return 1 - keep, node_day_event


# --------------------------------------------------------------------------- #
# Propagation simulation
# --------------------------------------------------------------------------- #
def simulate(nodes, edges, own_shock, node_day_event, args):
    N, T, E = len(nodes), args.n_days, len(edges)
    src, dst = edges.src.values, edges.dst.values
    w, lag = edges.dependency_weight.values, edges.lag_days.values
    has_in = np.bincount(dst, minlength=N) > 0
    target = nodes.target_inventory_days.values.copy()
    inv = target.copy()

    out_fill = np.ones((N, T))
    inv_h, short_h, edge_rows = np.zeros((N, T)), np.zeros((N, T)), []
    for t in range(T):
        ts = t - lag
        vals = np.where(ts >= 0, out_fill[src, np.maximum(ts, 0)], 1.0)
        inflow = np.where(has_in, np.bincount(dst, weights=w * vals, minlength=N), 1.0)
        raw_short = np.clip(1 - inflow, 0, 1)
        deficit = raw_short * (1 - args.spot_buy_frac)
        cover = np.minimum(inv, deficit)
        inv = inv - cover
        prod = 1 - (deficit - cover)
        inv = np.where(deficit < 1e-3, np.minimum(target, inv + args.replenish_rate), inv)
        out_fill[:, t] = np.minimum(1 - own_shock[:, t], prod)
        inv_h[:, t], short_h[:, t] = inv, raw_short
        contrib = w * (1 - vals)
        for e in np.where(contrib > args.attrib_threshold)[0]:
            # Attribute this propagation edge to the dominant event at the source node.
            # We look back lag[e] days to find which event was driving the source's output.
            src_t = max(0, t - int(lag[e]))
            eid = int(node_day_event[src[e], src_t])
            edge_rows.append((t, int(e), float(contrib[e]), eid))
    return out_fill, inv_h, short_h, edge_rows


# --------------------------------------------------------------------------- #
# News
# --------------------------------------------------------------------------- #
def build_news(events, nodes, args, rng):
    T, N = args.n_days, len(nodes)
    start = pd.Timestamp(args.start_date)
    rows = []

    def add(day, phase, etype, node, event_id, true_event):
        day = int(np.clip(day, 0, T - 1))
        c, ent = nodes.country[node], nodes.name[node]
        head = (rng.choice(NOISE_HEADLINES) if phase == "noise" else NEWS[etype][phase]).format(entity=ent, country=c)
        rows.append(dict(
            day=day, date=(start + pd.Timedelta(days=day)).date().isoformat(),
            headline=head, body=BODY[phase].format(entity=ent, country=c),
            node_id=int(node), entity=ent, country=c, phase=phase,
            event_type=etype if phase != "noise" else "none",
            event_id=event_id, is_true_event=bool(true_event),
            sentiment=round(float(rng.uniform(*SENT[phase])), 3),
            source_reliability=round(float(rng.uniform(*REL[phase])), 3)))

    for ev in events:
        if rng.random() > args.news_coverage:
            continue  # silent event: only structured signals reveal it
        et, epi, t0, d = ev["event_type"], ev["epicenter_node"], ev["start_day"], ev["duration_days"]
        plan = []
        if rng.random() < EVENT_TYPES[et]["early"]:
            plan.append(("warning", t0 - int(rng.integers(1, args.early_lead_max + 1))))
        plan.append(("onset", t0 + int(rng.integers(0, args.news_lag_max + 1))))
        n_art = 1 + int(rng.poisson(max(args.mean_articles - 1, 0)))
        for _ in range(max(0, n_art - len(plan) - 1)):
            plan.append(("onset", t0 + int(rng.integers(0, max(1, d)))))
        plan.append(("recovery", t0 + d + int(rng.integers(0, 3))))
        for phase, day in plan:
            add(day, phase, et, epi, ev["event_id"], True)

    for _ in range(int(round(args.false_rumor_ratio * args.n_events))):
        add(int(rng.integers(0, T)), "rumor", rng.choice(list(EVENT_TYPES)),
            int(rng.integers(N)), -1, False)
    for _ in range(int(round(args.noise_articles_per_week * T / 7))):
        add(int(rng.integers(0, T)), "noise", "none", int(rng.integers(N)), -1, False)

    df = pd.DataFrame(rows).sort_values("day", kind="stable").reset_index(drop=True)
    df.insert(0, "news_id", np.arange(len(df)))
    return df


def news_risk_matrix(news, nodes, T):
    """[T, N] trailing-7-day negative-sentiment x reliability score (country + direct mentions)."""
    cidx = {c: i for i, c in enumerate(COUNTRY_NAMES)}
    N = len(nodes)
    cr, nr = np.zeros((T, len(COUNTRY_NAMES))), np.zeros((T, N))
    for r in news.itertuples():
        s = max(0.0, -r.sentiment) * r.source_reliability
        cr[r.day, cidx[r.country]] += s
        nr[r.day, r.node_id] += s
    roll = lambda a: pd.DataFrame(a).rolling(7, min_periods=1).sum().values
    return roll(cr)[:, nodes.country.map(cidx).values] + 2 * roll(nr)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    T = args.n_days

    nodes = build_nodes(args, rng)
    edges = build_edges(nodes, args, rng)
    N, E = len(nodes), len(edges)

    sea = edges[edges.transport_mode == "sea"]
    port_dep = np.zeros(N)
    port_dep[np.unique(np.concatenate([sea.src.values, sea.dst.values]))] = 1.0
    nodes["port_dependent"] = port_dep.astype(int)
    nodes["in_degree"] = np.bincount(edges.dst, minlength=N)
    nodes["out_degree"] = np.bincount(edges.src, minlength=N)
    crit = np.bincount(edges.src, weights=edges.dependency_weight, minlength=N)
    nodes["criticality"] = np.round(crit / max(crit.max(), 1e-9), 4)

    events = build_events(nodes, port_dep, args, rng)
    own_shock, node_day_event = build_own_shock(nodes, events, args, rng)
    out_fill, inv_h, short_h, edge_rows = simulate(nodes, edges, own_shock, node_day_event, args)

    news = build_news(events, nodes, args, rng)
    news_risk = news_risk_matrix(news, nodes, T).T          # [N, T]

    # ---- noisy observable features [N, T] ---------------------------------
    # v2.b: raise default noise if version is v2 and user did not override obs_noise
    import sys
    if getattr(args, 'version', 'v1') == 'v2' and args.obs_noise == 0.05:
        args.obs_noise = 0.15  # v2 default

    sd = args.obs_noise
    shape = (N, T)
    base_util = nodes.base_utilization.values[:, None]
    rel = nodes.base_reliability.values[:, None]
    inventory_days = np.clip(inv_h + rng.normal(0, sd * 10, shape), 0, None)

    if getattr(args, 'version', 'v1') == 'v2':
        # v2.a: reporting lag for utilization and on_time_delivery
        # Draw per-node lag in {1, 2} with separate RNG call (after all v1 RNG calls are exhausted)
        node_lags = rng.integers(1, 3, size=N)  # [N], values in {1, 2}
        utilization_true = np.clip(base_util * out_fill + rng.normal(0, sd * .6, shape), 0, 1)
        on_time_true = np.clip(out_fill * (.85 + .15 * rel) + rng.normal(0, sd, shape), 0, 1)
        # Apply lag: for node i at day t, observe value at day max(0, t - lag_i)
        utilization = np.zeros_like(utilization_true)
        on_time = np.zeros_like(on_time_true)
        for i in range(N):
            lag_i = int(node_lags[i])
            for t in range(T):
                utilization[i, t] = utilization_true[i, max(0, t - lag_i)]
                on_time[i, t] = on_time_true[i, max(0, t - lag_i)]

        # v2.c: market-level spot_price_index (echelon-group aggregate shortfall)
        echelon_arr = nodes.echelon.values  # [N]
        # Compute per-echelon mean shortfall (1 - out_fill) across all nodes in that echelon
        shortfall = 1.0 - out_fill  # [N, T]
        group_shortfall = np.zeros((N, T), dtype=np.float32)
        for ech in range(5):
            mask = (echelon_arr == ech)
            if mask.sum() > 0:
                ech_mean_shortfall = shortfall[mask].mean(axis=0)  # [T]
                group_shortfall[mask, :] = ech_mean_shortfall[None, :]
        price = np.ones(shape, dtype=np.float64)
        target_price = 1 + 1.5 * group_shortfall + 1.0 * short_h
        for t in range(1, T):
            price[:, t] = .8 * price[:, t - 1] + .2 * target_price[:, t]
        price = price + rng.normal(0, sd * .5, shape)
    else:
        # v1 original logic
        utilization = np.clip(base_util * out_fill + rng.normal(0, sd * .6, shape), 0, 1)
        on_time = np.clip(out_fill * (.85 + .15 * rel) + rng.normal(0, sd, shape), 0, 1)
        lead_ratio = np.clip(1 + 2.0 * short_h + rng.normal(0, sd, shape), .5, None)
        price = np.ones(shape)
        target_price = 1 + 1.5 * (1 - out_fill) + 1.0 * short_h
        for t in range(1, T):                                    # EMA-smoothed spot price
            price[:, t] = .8 * price[:, t - 1] + .2 * target_price[:, t]
        price = price + rng.normal(0, sd * .5, shape)

    if getattr(args, 'version', 'v1') == 'v2':
        lead_ratio = np.clip(1 + 2.0 * short_h + rng.normal(0, sd, shape), .5, None)

    feats = [inventory_days, utilization, on_time, lead_ratio, price, news_risk]
    x_dyn = np.stack(feats, axis=-1).transpose(1, 0, 2).astype(np.float32)   # [T, N, F]
    x_dyn[rng.random(x_dyn.shape) < args.missing_rate] = np.nan

    # ---- labels -----------------------------------------------------------
    H, thr = args.horizon, args.disruption_threshold
    dis_now = out_fill < thr
    y_h = np.zeros((N, T), dtype=np.int8)
    y_sev = np.zeros((N, T), dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    for t in range(T - H):
        win = out_fill[:, t + 1:t + H + 1]
        y_h[:, t] = (win < thr).any(axis=1)
        y_sev[:, t] = 1 - win.min(axis=1)
        valid[t] = True
    y_onset = ((y_h == 1) & (~dis_now)).astype(np.int8)
    tr_end, va_end = int(T * args.train_frac), int(T * (args.train_frac + args.val_frac))
    split = np.where(np.arange(T) < tr_end, 0, np.where(np.arange(T) < va_end, 1, 2))

    # ---- static / edge tensors -------------------------------------------
    onehot = np.eye(len(ECHELONS))[nodes.echelon.values]
    cap = np.log(nodes.capacity.values)
    x_static = np.column_stack([
        onehot, nodes.lat / 90, nodes.lon / 180, (cap - cap.mean()) / cap.std(),
        nodes.target_inventory_days / 30, nodes.resilience, nodes.financial_health,
        nodes.base_reliability, nodes.in_degree / max(nodes.in_degree.max(), 1),
        nodes.out_degree / max(nodes.out_degree.max(), 1), nodes.criticality,
        nodes.port_dependent]).astype(np.float32)
    static_names = [f"is_{e}" for e in ECHELONS] + [
        "lat_norm", "lon_norm", "log_capacity_z", "target_inv_days_norm", "resilience",
        "financial_health", "base_reliability", "in_degree_norm", "out_degree_norm",
        "criticality", "port_dependent"]
    mode_oh = np.column_stack([(edges.transport_mode == m).astype(float)
                               for m in ["road", "rail", "sea", "air"]])
    edge_attr = np.column_stack([edges.distance_km / 1e4, edges.lead_time_days / 30,
                                 edges.dependency_weight, edges.is_single_source,
                                 mode_oh]).astype(np.float32)
    edge_names = ["distance_norm", "lead_time_norm", "dependency_weight", "is_single_source",
                  "mode_road", "mode_rail", "mode_sea", "mode_air"]
    edge_gt = np.zeros((T, E), dtype=np.float32)
    for t, e, c, _eid in edge_rows:
        edge_gt[t, e] = c

    # ---- write files -----------------------------------------------------
    nodes.to_csv(f"{args.out_dir}/nodes.csv", index=False)
    edges.to_csv(f"{args.out_dir}/edges.csv", index=False)
    pd.DataFrame([{k: v for k, v in ev.items() if not k.startswith("_")} for ev in events]
                 ).to_csv(f"{args.out_dir}/events.csv", index=False)
    news.to_csv(f"{args.out_dir}/news.csv", index=False)

    ea = pd.DataFrame(edge_rows, columns=["day", "edge_id", "contribution", "event_id"])
    ea["dst_node"] = edges.dst.values[ea.edge_id]
    ea["dst_disrupted"] = dis_now[ea.dst_node, ea.day].astype(int) if len(ea) else []
    ea.round(4).to_csv(f"{args.out_dir}/edge_attribution.csv", index=False)

    ts = pd.DataFrame({
        "day": np.repeat(np.arange(T), N), "node_id": np.tile(np.arange(N), T),
        **{f: x_dyn[:, :, i].reshape(-1) for i, f in enumerate(DYN_FEATURES)},
        "output_fill_rate": out_fill.T.reshape(-1),
        "disrupted_now": dis_now.T.reshape(-1).astype(int),
        f"y_disrupt_next_{H}d": y_h.T.reshape(-1),
        f"y_onset_next_{H}d": y_onset.T.reshape(-1),
        f"y_severity_next_{H}d": y_sev.T.reshape(-1),
        "label_valid": np.repeat(valid, N).astype(int),
        "split": np.repeat(np.array(["train", "val", "test"])[split], N)})
    ts.round(4).to_csv(f"{args.out_dir}/node_timeseries.csv", index=False)

    np.savez_compressed(
        f"{args.out_dir}/graph_tensors.npz",
        edge_index=np.vstack([edges.src.values, edges.dst.values]).astype(np.int64),
        x_static=x_static, edge_attr=edge_attr, x_dyn=x_dyn,
        y_disrupt=y_h.T, y_onset=y_onset.T, y_severity=y_sev.T,
        disrupted_now=dis_now.T.astype(np.int8), label_valid=valid, split=split,
        edge_gt_contribution=edge_gt)
    with open(f"{args.out_dir}/meta.json", "w") as f:
        json.dump(dict(dyn_features=DYN_FEATURES, static_features=static_names,
                       edge_features=edge_names, split_codes={"0": "train", "1": "val", "2": "test"},
                       shapes=dict(x_dyn=list(x_dyn.shape), x_static=list(x_static.shape),
                                   edge_attr=list(edge_attr.shape), edge_index=[2, E])), f, indent=2)
    with open(f"{args.out_dir}/config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- summary ---------------------------------------------------------
    print(f"nodes={N} edges={E} days={T} events={len(events)} news={len(news)}")
    print("single-sourced nodes: %.0f%% | avg in-degree (non-raw): %.2f" % (
        100 * edges.groupby("dst").is_single_source.first().mean(),
        edges.groupby("dst").size().mean()))
    for s, name in enumerate(["train", "val", "test"]):
        m = (split == s) & valid
        print(f"{name:5s}: P(disrupted in next {H}d) = {y_h[:, m].mean():.3f}, "
              f"P(onset) = {y_onset[:, m].mean():.3f}")
    print("events by type:", pd.DataFrame(events).event_type.value_counts().to_dict())
    print(f"saved to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
