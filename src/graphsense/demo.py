"""Week 8: build results/demo.html, a single offline page with no server.

The first half walks through stored alerts: supplier links, the evidence given to the
LLM, its memo, the checker's verdict, and what the simulator says really happened.
The second half charts the headline results. Everything is read from results/; nothing
is computed by a model when the page is open.

Usage: python -m graphsense.demo
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Tuple

import pandas as pd

from graphsense.memo import evidence_lines, header, load
from graphsense.utils import get_project_root

RES = get_project_root() / "results"

LABELS = {
    "GATv2 (L=2)": "Graph attention (GATv2)", "GCN (upstream, L=2)": "Graph convolution (GCN)",
    "TemporalGAT (K=7)": "Temporal graph attention", "XGBoost (node_only)": "XGBoost, own features",
    "nearest_anomaly": "Nearest unusual supplier", "dep_weight": "Dependency weight", "occlusion": "Remove one link",
    "attn_rollout": "Attention, all layers", "attn_last": "Attention, last layer", "gradient": "Gradient",
    "gnnexplainer": "GNNExplainer", "simulator risk score": "Simulator's risk score", "text: rules": "Text, keyword rules",
    "text: llama3.2:3b": "Text, llama3.2:3b", "text: qwen2.5:3b": "Text, qwen2.5:3b",
}
CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--blue:#257de0;--good:#0aac23;--bad:#dc3c3d;--tint:#eaf3fd}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--blue:#338ced;--tint:#14273d}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:32px 20px 64px}h1{font-size:30px;line-height:1.2;margin:0 0 8px}h2{font-size:22px;margin:48px 0 8px}h3{font-size:16px;margin:24px 0 8px}
p{max-width:70ch;margin:0 0 12px}.muted{color:var(--ink2)}select{font:inherit;padding:8px;max-width:100%;background:var(--surface);color:var(--ink);border:1px solid var(--ink2);border-radius:6px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:32px;margin-top:16px}@media(max-width:800px){.cols{grid-template-columns:minmax(0,1fr)}}
ul{padding:0;margin:0;list-style:none}#evidence li{display:grid;grid-template-columns:40px 1fr;padding:8px;border-top:1px solid var(--grid);font-size:14px}#evidence li.on{background:var(--tint)}
button.cite{font:600 13px system-ui;padding:2px 8px;margin-right:4px;border:1px solid var(--blue);border-radius:4px;background:none;color:var(--ink);cursor:pointer}button.cite:hover,button.cite:focus-visible{background:var(--tint)}
.ok::before{content:"\\2713  ";color:var(--good);font-weight:700}.no::before{content:"\\2717  ";color:var(--bad);font-weight:700}
svg{display:block;width:100%;height:auto;background:var(--surface);border-radius:6px}svg text{fill:var(--ink);font:13px system-ui}svg .s{fill:var(--ink2)}.scroll{overflow-x:auto}.scroll svg{min-width:460px;max-width:820px}
details{margin:8px 0}table{border-collapse:collapse;font-size:14px}td,th{padding:4px 12px 4px 0;text-align:left;border-bottom:1px solid var(--grid)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);padding:4px 8px;border-radius:4px;font-size:13px;display:none;max-width:280px}
"""

JS = """
const $=i=>document.getElementById(i),el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
const NS='http://www.w3.org/2000/svg',sv=(t,a,x)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e};
function cites(ids){const s=el('span');ids.forEach(i=>{const b=el('button','cite',i);b.onclick=()=>{document.querySelectorAll('#evidence li').forEach(l=>l.classList.toggle('on',l.dataset.id===i));const t=document.querySelector(`#evidence li[data-id="${i}"]`);if(t)t.scrollIntoView({block:'nearest'})};s.append(b)});return s}
function graph(d){const g=$('graph');g.replaceChildren();const hop={[d.name]:0};for(let k=0;k<4;k++)d.edges.forEach(e=>{if(e.dst in hop&&!(e.src in hop))hop[e.src]=hop[e.dst]+1});
 // a second-tier link whose buyer supplies the facility, but whose last step did not raise the score
 const faint=[...new Set(d.edges.filter(e=>!(e.dst in hop)).map(e=>e.dst))];faint.forEach(n=>hop[n]=1);d.edges.forEach(e=>{if(!(e.src in hop))hop[e.src]=hop[e.dst]+1});
 const cols={};Object.entries(hop).forEach(([n,h])=>(cols[h]=cols[h]||[]).push(n));const H=Math.max(1,...Object.values(cols).map(c=>c.length))*56+40,m=Math.max(1,...Object.values(hop));
 g.setAttribute('viewBox',`0 0 640 ${H}`);const pos={};for(const h in cols)cols[h].forEach((n,i)=>pos[n]=[560-h*(460/m),H*(i+1)/(cols[h].length+1)]);
 const mx=Math.max(...d.edges.map(e=>e.imp),1e-9);
 d.edges.forEach(e=>{if(!pos[e.src]||!pos[e.dst])return;const [a,b]=pos[e.src],[c,f]=pos[e.dst];const l=sv('line',{x1:a+10,y1:b,x2:c-10,y2:f,stroke:'var(--blue)','stroke-width':1+5*e.imp/mx,'stroke-linecap':'round'});l.dataset.tip=`${e.src} to ${e.dst}: removing this link lowers the risk score by ${(100*e.imp).toFixed(1)} points`;g.append(l)});
 faint.forEach(n=>{const [a,b]=pos[n],[c,f]=pos[d.name];const l=sv('line',{x1:a+10,y1:b,x2:c-10,y2:f,stroke:'var(--ink2)','stroke-width':1,'stroke-dasharray':'4 4'});l.dataset.tip=`${n} supplies ${d.name}, but removing that link is not among the links that lower the score most`;g.append(l)});
 for(const n in pos){const [x,y]=pos[n];g.append(sv('circle',{cx:x,cy:y,r:8,fill:n===d.name?'var(--ink)':'var(--blue)',stroke:'var(--surface)','stroke-width':2}),sv('text',{x,y:y-14,'text-anchor':'middle'},n))}
 if(!d.edges.length)g.append(sv('text',{x:20,y:30,class:'s'},'No supplier link raises this score.'))}
function show(i){const d=DATA[i];$('head').textContent=d.header;graph(d);
 const ev=$('evidence');ev.replaceChildren();d.lines.forEach(([id,t])=>{const l=el('li');l.dataset.id=id;l.append(el('strong','',id),el('span','',t));ev.append(l)});
 const m=$('memo');m.replaceChildren();if(!d.memo){m.append(el('p','','The model did not return a valid memo.'))}else{m.append(el('p','',d.memo.summary),el('h3','','Likely causes'));
 d.memo.causes.forEach(c=>{const p=el('p');p.append(el('strong','',c.facility+'. '),document.createTextNode(c.reason+' '),cites(c.evidence));m.append(p)});m.append(el('h3','','Suggested actions'));
 d.memo.actions.forEach(a=>{const p=el('p');p.append(document.createTextNode(a.action+' '),cites(a.evidence));m.append(p)})}
 const c=$('check');c.replaceChildren();if(d.bad.length)d.bad.forEach(b=>c.append(el('li','no',b)));else c.append(el('li','ok','Every cited id, facility and number is in the evidence.'));
 $('truth').textContent=d.truth}
const s=$('pick');DATA.forEach((d,i)=>{const o=el('option','',d.label);o.value=i;s.append(o)});s.onchange=()=>show(+s.value);show(0);
const tip=$('tip');document.addEventListener('pointermove',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');if(!t){tip.style.display='none';return}tip.textContent=t.dataset.tip;tip.style.display='block';tip.style.left=Math.min(e.clientX+12,innerWidth-290)+'px';tip.style.top=e.clientY+14+'px'});
"""


def interval_chart(rows: List[Tuple[str, float, float, float]], axis: str, zero: float = 0.0, fmt: str = "{:+.3f}") -> str:
    """Horizontal dot-and-interval chart with a reference line at `zero`, plus a data table."""
    esc = html.escape
    lo, hi = min([zero] + [r[2] for r in rows]), max([zero] + [r[3] for r in rows])
    pad = (hi - lo) * .06 or .01
    lo, hi = lo - pad, hi + pad
    x = lambda v: 220 + (v - lo) / (hi - lo) * 340
    h = 32 * len(rows) + 56
    out = [f'<div class="scroll"><svg viewBox="0 0 640 {h}" role="img" aria-label="{esc(axis)}">',
           f'<line x1="{x(zero):.1f}" x2="{x(zero):.1f}" y1="8" y2="{h - 44}" stroke="var(--ink2)"/>']
    rows = [(LABELS.get(r[0], r[0]), *r[1:]) for r in rows]
    for i, (name, v, a, b) in enumerate(rows):
        y = 26 + 32 * i
        t = f"{name}: {fmt.format(v)}, 95% interval {fmt.format(a)} to {fmt.format(b)}"
        out.append(f'<g data-tip="{esc(t)}"><rect x="0" y="{y - 16}" width="640" height="32" fill="transparent"/>'
                   f'<text x="206" y="{y + 4}" text-anchor="end">{esc(name)}</text>'
                   f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}" stroke="var(--blue)" stroke-width="2"/>'
                   f'<circle cx="{x(v):.1f}" cy="{y}" r="5" fill="var(--blue)" stroke="var(--surface)" stroke-width="2"/>'
                   f'<text x="572" y="{y + 4}">{fmt.format(v)}</text></g>')
    out.append(f'<text class="s" x="{x(zero):.1f}" y="{h - 28}" text-anchor="middle">{fmt.format(zero).lstrip("+")}</text>'
               f'<text class="s" x="390" y="{h - 8}" text-anchor="middle">{esc(axis)}</text></svg></div>')
    return "".join(out) + table(["", "Estimate", "Low", "High"], [[r[0]] + [fmt.format(v) for v in r[1:]] for r in rows])


def table(cols: List[str], rows: List[List[Any]]) -> str:
    e = lambda v: html.escape(str(v))
    return ("<details><summary>Show as table</summary><div class='scroll'><table><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) +
            "</tr>" + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in r) + "</tr>" for r in rows) + "</table></div></details>")


def alerts() -> List[Dict[str, Any]]:
    """Stored alerts with the memo from whichever model passes the checks most often."""
    packs, truth = load()
    memos = [json.loads(x) for x in (RES / "week6_memos.jsonl").read_text().splitlines()]
    sc = pd.read_csv(RES / "week6_memo_scores.csv")
    model = sc[sc.method == "repaired"].groupby("model")["clean"].mean().idxmax()
    by = {m["pack_id"]: m for m in memos if m["method"] == "repaired" and m["model"] == model}
    out = []
    for p in [p for p in packs if p["pack_id"] in by]:
        t, m = truth[p["pack_id"]], by[p["pack_id"]]
        if not t["onset"]:
            w = "False alarm: no disruption started in the next 7 days."
        elif t["true_direct_suppliers"]:
            w = "A disruption did start. Shortfalls reached the facility from " + ", ".join(t["true_direct_suppliers"]) + "."
            w += {"both": " The facility was also hit directly by an event."}.get(t["cause"], "")
        else:
            w = "A disruption did start, with no shortfall arriving from a supplier."
        out.append(dict(name=p["node_name"], label=f"{p['node_name']}, day {p['day']}, risk score {100 * p['predicted_prob']:.0f} "
                        f"(data seed {p['pack_id'].split('_')[0][1:]})", header=header(p),
                        lines=[(i, x) for i, x, _ in evidence_lines(p)], memo=m["memo"], bad=m["violations"], truth=w, real=bool(t["onset"]), model=model,
                        edges=[dict(src=e["src_name"], dst=e["dst_name"], imp=e["importance"]) for e in p["top_edges"]]))
    return out


def charts() -> str:
    st = pd.read_csv(RES / "week5c_stats.csv")
    ref = "XGBoost (node_neighbour_v2)"
    rows = [(r.model_a, r.ensemble_diff, r.ci_lo, r.ci_hi) for r in st[st.model_b == ref].itertuples()]
    rows += [(r.model_b, -r.ensemble_diff, -r.ci_hi, -r.ci_lo) for r in st[st.model_a == ref].itertuples()]
    ex = pd.read_csv(RES / "week5c_explainers.csv")
    er = [(r.explainer, r.auroc, *json.loads(r.auroc_ci)) for r in ex[ex.explainer != "random"].itertuples()]
    nd = pd.read_csv(RES / "week6_news_downstream_summary.csv").dropna(subset=["diff"])
    nr = [(r.variant, r.diff, r.lo, r.hi) for r in nd.itertuples()]
    return ("<h3>Models compared with XGBoost on neighbour features</h3><p class='muted'>Difference in test PR-AUC. Left of the line is worse than XGBoost.</p>"
            + interval_chart(sorted(rows, key=lambda r: -r[1]), "PR-AUC difference") +
            "<h3>How well each method finds the supplier links that caused the disruption</h3><p class='muted'>AUROC against the simulator's record. 0.5 is guessing. "
            "The top two use no trained model: one looks for unusual readings at nearby suppliers, the other uses the buyer's share of supply.</p>"
            + interval_chart(sorted(er, key=lambda r: -r[1]), "AUROC", .5, "{:.3f}") +
            "<h3>Adding news to XGBoost</h3><p class='muted'>Difference in test PR-AUC against the same model with no news.</p>"
            + interval_chart(sorted(nr, key=lambda r: -r[1]), "PR-AUC difference", fmt="{:+.4f}"))


def main() -> None:
    a = alerts()
    data = json.dumps(a).replace("</", "<\\/")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GraphSense demo</title><style>{CSS}</style></head><body><main>
<h1>GraphSense demo</h1>
<p>GraphSense predicts which facilities in a simulated supply network will be disrupted in the next 7 days. A local language model then explains each alert, using only numbered evidence.</p>
<p class="muted">All data is synthetic. The alerts and memos were generated earlier and stored; nothing runs live on this page.</p>
<h2>Explore an alert</h2>
<p>{sum(x["real"] for x in a)} of these {len(a)} alerts were followed by a disruption. The rest were false alarms.</p>
<label for="pick">Alert </label><select id="pick"></select>
<p id="head" style="margin-top:16px"></p>
<div class="cols"><section><h3>Supplier links behind the score</h3><svg id="graph" role="img" aria-label="Supplier links behind the score"></svg>
<p class="muted" style="font-size:14px;margin-top:8px">Goods flow left to right. A thicker line means removing that link lowers the score more. Dashed links are not among the top contributors.</p>
<h3>Evidence</h3><ul id="evidence"></ul></section>
<section><h3>Memo written by {html.escape(a[0]['model'])}</h3><div id="memo"></div><h3>Automatic check</h3><ul id="check"></ul>
<p class="muted" style="font-size:14px;margin-top:8px">The check covers ids, facilities and numbers. It does not judge whether the wording is right.</p>
<h3>What really happened</h3><p id="truth"></p></section></div>
<h2>Results</h2><p>Averages over 5 simulated networks, with 95% intervals.</p>{charts()}
</main><div id="tip"></div><script>const DATA={data};{JS}</script></body></html>"""
    (RES / "demo.html").write_text(page)
    print("wrote", RES / "demo.html", f"({len(page) // 1024} KB, {len(a)} alerts)")


if __name__ == "__main__":
    main()
