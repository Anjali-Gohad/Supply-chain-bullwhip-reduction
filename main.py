"""
main.py  —  FastAPI server for Beer Game Dashboard
────────────────────────────────────────────────────
1. Runs your original test_environment.py simulation
2. Serves results as JSON via /api/simulate
3. Serves the dashboard HTML at /

Usage:
    pip install fastapi uvicorn numpy
    python main.py

Then open:  http://localhost:8000
"""

import os, csv, json
import numpy as np
from collections import deque
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ══════════════════════════════════════════════════════════════
#  SIMULATION ENGINE  (your original test_environment.py logic)
# ══════════════════════════════════════════════════════════════

NODE_NAMES    = ["Retailer", "Wholesaler", "Distributor", "Manufacturer"]
HOLDING_COSTS = [4, 2, 2, 2]
BACKLOG_COSTS = [10, 4, 4, 4]
LEAD_TIME     = 2
MAX_ORDER     = 29
INIT_INV      = 12
INIT_PIPE     = 4

class Node:
    def __init__(self, i):
        self.holding = HOLDING_COSTS[i]
        self.backlog_c = BACKLOG_COSTS[i]
        self.inv = float(INIT_INV)
        self.backlog = 0.0
        self.pipeline = deque([float(INIT_PIPE)] * LEAD_TIME, maxlen=LEAD_TIME)
        self.total_cost = 0.0

    def receive(self):        self.inv += self.pipeline[0]
    def pipe_total(self):     return sum(self.pipeline)
    def inv_pos(self):        return self.inv - self.backlog + self.pipe_total()

    def fulfill(self, demand):
        needed  = demand + self.backlog
        shipped = min(self.inv, needed)
        self.inv    -= shipped
        self.backlog = needed - shipped
        return shipped

    def add_pipe(self, qty):  self.pipeline.append(float(qty))

    def cost(self):
        c = self.holding * max(self.inv, 0) + self.backlog_c * self.backlog
        self.total_cost += c
        return c

def order_up_to(node, target):
    return int(min(max(0, round(target - node.inv_pos())), MAX_ORDER))

def load_csv(path):
    vals = []
    with open(path) as f:
        for row in csv.DictReader(f):
            vals.append(float(row["customer_demand"]))
    return np.array(vals)

def generate_demand(mode, n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if mode == "uniform":
        return rng.integers(8, 13, size=n).astype(float)
    elif mode == "constant":
        return np.full(n, 10.0)
    elif mode == "step":
        d = np.where(t < n//2, 10.0, 16.0) + rng.normal(0, 0.3, n)
        return np.clip(d, 1, 29)
    elif mode == "seasonal":
        d = 10 + 4*np.sin(2*np.pi*t/50) + rng.normal(0, 0.5, n)
        return np.clip(d, 1, 29)
    elif mode == "shock":
        d = rng.integers(8, 13, size=n).astype(float)
        d[300:315] = 25
        return d
    elif mode == "ramp":
        d = np.linspace(8, 18, n) + rng.normal(0, 0.5, n)
        return np.clip(d, 1, 29)
    return rng.integers(8, 13, size=n).astype(float)

def run_simulation(demands, target=35):
    nodes = [Node(i) for i in range(4)]
    hist = {k: {n: [] for n in NODE_NAMES} for k in
            ["orders","invs","backlogs","costs","shipments","pipeline"]}
    hist["demand"] = []

    for t, demand in enumerate(demands):
        for nd in nodes: nd.receive()
        actions = [order_up_to(nd, target) for nd in nodes]
        dem_each = [demand] + [float(actions[i]) for i in range(3)]
        shipped  = [nd.fulfill(dem_each[i]) for i, nd in enumerate(nodes)]
        for i in range(1, 4): nodes[i-1].add_pipe(shipped[i])
        nodes[3].add_pipe(actions[3])
        costs = [nd.cost() for nd in nodes]
        hist["demand"].append(round(float(demand), 2))
        for i, name in enumerate(NODE_NAMES):
            hist["orders"][name].append(actions[i])
            hist["invs"][name].append(round(nodes[i].inv, 2))
            hist["backlogs"][name].append(round(nodes[i].backlog, 2))
            hist["costs"][name].append(round(costs[i], 2))
            hist["shipments"][name].append(round(shipped[i], 2))
            hist["pipeline"][name].append(round(nodes[i].pipe_total(), 2))

    # Metrics
    d_arr  = np.array(hist["demand"])
    d_var  = float(np.var(d_arr)) if len(d_arr) > 1 else 1.0
    d_mean = float(np.mean(d_arr))
    metrics = {}
    total_cost = 0
    for name in NODE_NAMES:
        ords = np.array(hist["orders"][name])
        invs = np.array(hist["invs"][name])
        bls  = np.array(hist["backlogs"][name])
        cs   = np.array(hist["costs"][name])
        vr   = float(np.var(ords)) / d_var if d_var > 0 else 0
        tc   = float(np.sum(cs))
        total_cost += tc
        metrics[name] = {
            "total_cost":        round(tc, 1),
            "mean_inventory":    round(float(np.mean(invs)), 2),
            "max_inventory":     round(float(np.max(invs)), 2),
            "mean_backlog":      round(float(np.mean(bls)),  2),
            "max_backlog":       round(float(np.max(bls)),   2),
            "order_variance":    round(float(np.var(ords)),  4),
            "variance_ratio":    round(vr, 4),
            "service_level":     round(float(np.mean(bls == 0)), 4),
            "mean_order":        round(float(np.mean(ords)), 2),
        }
    return {
        "meta": {
            "n_periods":       len(demands),
            "demand_mean":     round(d_mean, 2),
            "demand_variance": round(d_var,  4),
            "total_system_cost": round(total_cost, 1),
        },
        "history": hist,
        "metrics": metrics,
    }

# ══════════════════════════════════════════════════════════════
#  API ROUTES
# ══════════════════════════════════════════════════════════════

@app.get("/api/simulate")
def api_simulate(
    mode:    str   = Query("uniform", description="uniform|constant|step|seasonal|shock|ramp|csv"),
    n:       int   = Query(1000,  description="Number of periods"),
    target:  int   = Query(35,    description="Order-Up-To target stock"),
    seed:    int   = Query(42,    description="Random seed"),
    csv:     str   = Query("",    description="Path to CSV file (when mode=csv)"),
):
    if mode == "csv":
        if not csv or not os.path.exists(csv):
            return JSONResponse({"error": f"CSV not found: '{csv}'"}, status_code=400)
        demands = load_csv(csv)
    else:
        demands = generate_demand(mode, n, seed)
    result = run_simulation(demands, target)
    result["meta"]["mode"] = mode
    return result

@app.get("/api/csv_list")
def csv_list():
    """Return all demand_*.csv files found in current directory."""
    files = [f for f in os.listdir(".") if f.startswith("demand_") and f.endswith(".csv")]
    return {"files": sorted(files)}

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return HTML_PAGE

# ══════════════════════════════════════════════════════════════
#  DASHBOARD HTML  (embedded — no separate file needed)
# ══════════════════════════════════════════════════════════════

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Beer Game Dashboard</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=DM+Sans:wght@300;400;600;700&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#08090f;--s1:#0f1220;--s2:#151929;--bdr:#1c2840;
  --r:#00c8ff;--w:#ff7043;--d:#69f0ae;--m:#ce93d8;--dem:#fdd835;
  --txt:#cdd6f4;--mut:#4a6080;--red:#ef5350;--grn:#66bb6a;
}
body{background:var(--bg);color:var(--txt);font-family:'DM Sans',sans-serif;min-height:100vh}
/* layout */
.wrap{max-width:1400px;margin:0 auto;padding:18px 20px}
h1{font-family:'IBM Plex Mono',monospace;font-size:22px;color:var(--r);letter-spacing:-0.5px;margin-bottom:2px}
.sub{font-size:12px;color:var(--mut);letter-spacing:2px;text-transform:uppercase;margin-bottom:18px}
/* controls */
.ctrl{background:var(--s1);border:1px solid var(--bdr);border-radius:10px;padding:14px 18px;
      display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;margin-bottom:16px}
.cg{display:flex;flex-direction:column;gap:4px}
.cg label{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:1px}
.cg select,.cg input{background:var(--bg);border:1px solid var(--bdr);color:var(--txt);
  border-radius:6px;padding:7px 10px;font-family:'IBM Plex Mono',monospace;font-size:12px;min-width:130px}
.cg select:focus,.cg input:focus{outline:none;border-color:var(--r)}
.btn{padding:8px 22px;border:none;border-radius:7px;cursor:pointer;
     font-family:'DM Sans',sans-serif;font-weight:700;font-size:14px;letter-spacing:.5px;transition:all .15s}
.btn-go{background:linear-gradient(135deg,#0088bb,#00c8ff);color:#000}
.btn-go:hover{transform:translateY(-1px);box-shadow:0 4px 20px rgba(0,200,255,.4)}
.btn-go:disabled{opacity:.4;cursor:not-allowed;transform:none}
/* status */
#status{font-family:'IBM Plex Mono',monospace;font-size:12px;color:var(--mut);padding:4px 0}
/* hidden */
.hidden{display:none!important}
/* bullwhip banner */
.bw-banner{border-radius:10px;padding:12px 18px;margin-bottom:14px;
           display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.bw-yes{background:rgba(239,83,80,.1);border:1px solid rgba(239,83,80,.4)}
.bw-no{background:rgba(102,187,106,.08);border:1px solid rgba(102,187,106,.3)}
.bw-tag{font-family:'IBM Plex Mono',monospace;font-weight:600;font-size:16px;
        padding:5px 16px;border-radius:20px}
.bw-yes .bw-tag{background:rgba(239,83,80,.2);color:var(--red)}
.bw-no  .bw-tag{background:rgba(102,187,106,.15);color:var(--grn)}
.bw-desc{font-size:13px;color:var(--mut)}
/* VR pills */
.vr-row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;align-items:center}
.vr-pill{padding:5px 14px;border-radius:6px;font-family:'IBM Plex Mono',monospace;font-size:13px;font-weight:600;border:1px solid}
.vr-ok  {background:rgba(102,187,106,.12);border-color:rgba(102,187,106,.4);color:var(--grn)}
.vr-mild{background:rgba(253,216,53,.1); border-color:rgba(253,216,53,.4); color:#fdd835}
.vr-high{background:rgba(255,152,0,.12); border-color:rgba(255,152,0,.4);  color:#ffa726}
.vr-sev {background:rgba(239,83,80,.12); border-color:rgba(239,83,80,.4);  color:var(--red)}
.vr-arrow{color:var(--mut);font-size:16px}
/* cost bar */
.cost-bar{background:var(--s1);border:1px solid var(--bdr);border-radius:10px;
          padding:12px 18px;margin-bottom:14px;display:flex;gap:24px;flex-wrap:wrap;align-items:center}
.cost-total{font-family:'IBM Plex Mono',monospace;font-size:26px;font-weight:600;color:#ffa726}
.cost-total-label{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:1px}
.cost-node{border-left:3px solid;padding-left:10px}
.cost-node .cn-name{font-size:11px;color:var(--mut);text-transform:uppercase}
.cost-node .cn-val{font-family:'IBM Plex Mono',monospace;font-size:16px;font-weight:600}
.cost-node .cn-svc{font-size:11px;color:var(--mut)}
/* grid of 4 echelon cards */
.echelon-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.ec{border-radius:10px;padding:14px;border:1px solid;position:relative;overflow:hidden}
.ec::before{content:'';position:absolute;top:0;left:0;right:0;height:3px}
.ec.r{border-color:rgba(0,200,255,.25);background:rgba(0,200,255,.04)} .ec.r::before{background:var(--r)}
.ec.w{border-color:rgba(255,112,67,.25);background:rgba(255,112,67,.04)} .ec.w::before{background:var(--w)}
.ec.d{border-color:rgba(105,240,174,.25);background:rgba(105,240,174,.04)} .ec.d::before{background:var(--d)}
.ec.m{border-color:rgba(206,147,216,.25);background:rgba(206,147,216,.04)} .ec.m::before{background:var(--m)}
.ec-name{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px}
.ec.r .ec-name{color:var(--r)} .ec.w .ec-name{color:var(--w)}
.ec.d .ec-name{color:var(--d)} .ec.m .ec-name{color:var(--m)}
.mrow{margin-bottom:7px}
.mlab{font-size:10px;color:var(--mut);text-transform:uppercase;letter-spacing:.5px}
.mval{font-family:'IBM Plex Mono',monospace;font-size:17px;font-weight:600}
.mbar{height:3px;border-radius:2px;margin-top:2px;background:rgba(255,255,255,.06)}
.mbar-fill{height:3px;border-radius:2px;transition:width .4s}
.v-inv{color:var(--grn)} .v-bl{color:var(--red)} .v-ord{color:var(--dem)}
.v-ship{color:#90caf9} .v-pipe{color:var(--m)} .v-cost{color:#ffa726}
/* charts 2x2 */
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}
.chart-box{background:var(--s1);border:1px solid var(--bdr);border-radius:10px;padding:14px 16px}
.chart-title{font-size:11px;text-transform:uppercase;letter-spacing:1.5px;color:var(--mut);margin-bottom:10px}
canvas{width:100%!important;display:block}
/* table */
.tbl-wrap{background:var(--s1);border:1px solid var(--bdr);border-radius:10px;
          padding:14px 18px;margin-bottom:14px;overflow-x:auto}
.tbl-wrap h3{font-size:11px;text-transform:uppercase;letter-spacing:1.5px;color:var(--mut);margin-bottom:10px}
table{width:100%;border-collapse:collapse;font-family:'IBM Plex Mono',monospace;font-size:11px}
th{padding:6px 8px;text-align:right;border-bottom:2px solid var(--bdr);
   font-size:10px;text-transform:uppercase;letter-spacing:.5px;color:var(--mut);white-space:nowrap}
th:first-child{text-align:left}
td{padding:5px 8px;text-align:right;border-bottom:1px solid rgba(255,255,255,.03)}
td:first-child{text-align:left;font-weight:600;color:var(--r)}
tr:hover td{background:rgba(255,255,255,.02)}
/* legend */
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:8px}
.li{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--mut)}
.ld{width:10px;height:10px;border-radius:50%}
/* period nav */
.pnav{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;align-items:center}
.pnav-label{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:1px;margin-right:4px}
.pb{padding:4px 14px;border-radius:5px;border:1px solid var(--bdr);background:var(--s1);
    color:var(--mut);cursor:pointer;font-family:'IBM Plex Mono',monospace;font-size:11px;transition:all .12s}
.pb:hover{border-color:var(--r);color:var(--txt)}
.pb.active{background:rgba(0,200,255,.12);border-color:var(--r);color:var(--r);font-weight:600}
/* snapshot header */
.snap-hdr{display:flex;align-items:center;gap:12px;margin-bottom:12px}
.snap-t{font-family:'IBM Plex Mono',monospace;font-size:24px;font-weight:600;color:var(--r)}
.snap-dem{background:rgba(253,216,53,.1);border:1px solid rgba(253,216,53,.3);
           border-radius:6px;padding:4px 14px;font-size:13px}
.snap-dem span{color:var(--dem);font-family:'IBM Plex Mono',monospace;font-weight:700;font-size:18px}
@media(max-width:900px){.echelon-grid,.charts{grid-template-columns:1fr 1fr}}
@media(max-width:600px){.echelon-grid,.charts{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <h1>🍺 Beer Game · Supply Chain Dashboard</h1>
  <div class="sub">4-Echelon · Order-Up-To Policy · Bullwhip Analysis</div>

  <!-- CONTROLS -->
  <div class="ctrl">
    <div class="cg">
      <label>Demand Mode</label>
      <select id="mode">
        <option value="uniform">Uniform [8–12]</option>
        <option value="constant">Constant = 10</option>
        <option value="step">Step Change</option>
        <option value="seasonal">Seasonal</option>
        <option value="shock">Shock Spike</option>
        <option value="ramp">Ramp</option>
        <option value="csv">From CSV file</option>
      </select>
    </div>
    <div class="cg" id="csv-group" style="display:none">
      <label>CSV filename (in project folder)</label>
      <select id="csvFile"><option value="">-- select --</option></select>
    </div>
    <div class="cg">
      <label>Periods</label>
      <input type="number" id="periods" value="1000" min="10" max="2000" style="width:90px">
    </div>
    <div class="cg">
      <label>Target Stock S*</label>
      <input type="number" id="target" value="35" min="5" max="100" style="width:90px">
    </div>
    <div class="cg">
      <label>Snapshot Every</label>
      <input type="number" id="interval" value="100" min="10" max="500" style="width:90px">
    </div>
    <div class="cg">
      <label>Seed</label>
      <input type="number" id="seed" value="42" style="width:80px">
    </div>
    <button class="btn btn-go" id="runBtn" onclick="run()">▶ Run</button>
  </div>
  <div id="status">Ready — click Run to simulate.</div>

  <!-- RESULTS -->
  <div id="results" class="hidden">
    <div id="bwBanner"></div>
    <div class="vr-row" id="vrRow"></div>
    <div class="cost-bar" id="costBar"></div>

    <!-- PERIOD NAV + SNAPSHOT -->
    <div class="pnav"><span class="pnav-label">Snapshot →</span><div id="pnavBtns" style="display:flex;gap:6px;flex-wrap:wrap"></div></div>
    <div style="background:var(--s1);border:1px solid var(--bdr);border-radius:10px;padding:14px 18px;margin-bottom:14px">
      <div class="snap-hdr">
        <div class="snap-t" id="snapT">T=0</div>
        <div class="snap-dem">Demand: <span id="snapD">—</span></div>
      </div>
      <div class="echelon-grid" id="ecGrid"></div>
    </div>

    <!-- CHARTS -->
    <div class="charts">
      <div class="chart-box"><div class="chart-title">Orders vs Customer Demand (Bullwhip)</div><canvas id="cOrders" height="180"></canvas></div>
      <div class="chart-box"><div class="chart-title">Inventory Levels</div><canvas id="cInv" height="180"></canvas></div>
      <div class="chart-box"><div class="chart-title">Backlogs</div><canvas id="cBl" height="180"></canvas></div>
      <div class="chart-box"><div class="chart-title">Shipments</div><canvas id="cShip" height="180"></canvas></div>
    </div>

    <!-- TABLE -->
    <div class="tbl-wrap">
      <h3>Snapshot Table — every interval period</h3>
      <div class="legend">
        <div class="li"><div class="ld" style="background:var(--dem)"></div>Demand</div>
        <div class="li"><div class="ld" style="background:var(--r)"></div>Retailer</div>
        <div class="li"><div class="ld" style="background:var(--w)"></div>Wholesaler</div>
        <div class="li"><div class="ld" style="background:var(--d)"></div>Distributor</div>
        <div class="li"><div class="ld" style="background:var(--m)"></div>Manufacturer</div>
      </div>
      <table>
        <thead><tr>
          <th>Period</th><th style="color:var(--dem)">Demand</th>
          <th style="color:var(--r)">R·Inv</th><th style="color:var(--r)">R·BL</th><th style="color:var(--r)">R·Ord</th><th style="color:var(--r)">R·Ship</th><th style="color:var(--r)">R·Cost</th>
          <th style="color:var(--w)">W·Inv</th><th style="color:var(--w)">W·BL</th><th style="color:var(--w)">W·Ord</th><th style="color:var(--w)">W·Ship</th><th style="color:var(--w)">W·Cost</th>
          <th style="color:var(--d)">D·Inv</th><th style="color:var(--d)">D·BL</th><th style="color:var(--d)">D·Ord</th><th style="color:var(--d)">D·Ship</th><th style="color:var(--d)">D·Cost</th>
          <th style="color:var(--m)">M·Inv</th><th style="color:var(--m)">M·BL</th><th style="color:var(--m)">M·Ord</th><th style="color:var(--m)">M·Ship</th><th style="color:var(--m)">M·Cost</th>
          <th style="color:#ffa726">SysCost</th>
        </tr></thead>
        <tbody id="tBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const NODES = ["Retailer","Wholesaler","Distributor","Manufacturer"];
const NC    = ["r","w","d","m"];
const COLS  = ["var(--r)","var(--w)","var(--d)","var(--m)"];
let SIM = null, SNAPS = [];

// CSV mode toggle
document.getElementById('mode').addEventListener('change', async e => {
  const show = e.target.value === 'csv';
  document.getElementById('csv-group').style.display = show ? '' : 'none';
  if (show) {
    const r = await fetch('/api/csv_list');
    const j = await r.json();
    const sel = document.getElementById('csvFile');
    sel.innerHTML = '<option value="">-- select --</option>' +
      j.files.map(f=>`<option value="${f}">${f}</option>`).join('');
  }
});

async function run() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  setStatus('⏳ Simulating…');
  document.getElementById('results').classList.add('hidden');

  const mode     = document.getElementById('mode').value;
  const n        = document.getElementById('periods').value;
  const target   = document.getElementById('target').value;
  const interval = parseInt(document.getElementById('interval').value) || 100;
  const seed     = document.getElementById('seed').value;
  const csvFile  = document.getElementById('csvFile').value;

  let url = `/api/simulate?mode=${mode}&n=${n}&target=${target}&seed=${seed}`;
  if (mode === 'csv') url += `&csv=${encodeURIComponent(csvFile)}`;

  try {
    const res = await fetch(url);
    const data = await res.json();
    if (data.error) { setStatus('❌ ' + data.error); btn.disabled=false; return; }
    SIM = data;
    render(data, interval);
    document.getElementById('results').classList.remove('hidden');
    setStatus(`✓ Done — ${data.meta.n_periods} periods · Mode: ${data.meta.mode} · Demand mean: ${data.meta.demand_mean}`);
  } catch(e) {
    setStatus('❌ Server error: ' + e.message);
  }
  btn.disabled = false;
}

function setStatus(msg) { document.getElementById('status').textContent = msg; }

function render(data, interval) {
  const {meta, history: h, metrics: m} = data;
  const T = h.demand.length;

  // Snapshots
  SNAPS = [];
  for (let t=0; t<T; t+=interval) SNAPS.push(t);
  if (SNAPS[SNAPS.length-1] !== T-1) SNAPS.push(T-1);

  renderBullwhip(m);
  renderCostBar(meta, m);
  renderPeriodNav(h, interval);
  showSnap(SNAPS[0], h);
  renderCharts(h, T);
  renderTable(h);
}

function vrClass(vr) {
  if (vr > 4)  return 'vr-sev';
  if (vr > 2)  return 'vr-high';
  if (vr > 1)  return 'vr-mild';
  return 'vr-ok';
}
function vrLabel(vr) {
  if (vr > 4)  return 'SEVERE ▲▲';
  if (vr > 2)  return 'Bullwhip ▲';
  if (vr > 1)  return 'Mild △';
  return 'OK ✓';
}

function renderBullwhip(m) {
  const vrs = NODES.map(n => m[n].variance_ratio);
  const detected = vrs[3] > vrs[0] && vrs.some(v=>v>1.5);
  const banner = document.getElementById('bwBanner');
  banner.className = 'bw-banner ' + (detected ? 'bw-yes' : 'bw-no');
  banner.innerHTML = `
    <div class="bw-tag">${detected ? '⚠ BULLWHIP DETECTED' : '✓ No Bullwhip'}</div>
    <div class="bw-desc">${detected
      ? 'Order variance amplifies upstream — classic bullwhip effect.'
      : 'Order variance does not systematically amplify upstream.'}</div>
    <div class="bw-desc" style="margin-left:auto;font-size:11px">
      VR = Var(Orders) / Var(CustomerDemand)
    </div>`;

  // VR pills chain
  const row = document.getElementById('vrRow');
  row.innerHTML = '';
  NODES.forEach((name,i) => {
    const vr = vrs[i];
    const pill = document.createElement('span');
    pill.className = 'vr-pill ' + vrClass(vr);
    pill.textContent = `${name}: ${vr.toFixed(3)} (${vrLabel(vr)})`;
    row.appendChild(pill);
    if (i < 3) { const a=document.createElement('span'); a.className='vr-arrow'; a.textContent='→'; row.appendChild(a); }
  });
}

function renderCostBar(meta, m) {
  const bar = document.getElementById('costBar');
  const nodeHtml = NODES.map((name,i) => `
    <div class="cost-node" style="border-color:${COLS[i]}">
      <div class="cn-name">${name}</div>
      <div class="cn-val" style="color:${COLS[i]}">$${m[name].total_cost.toLocaleString()}</div>
      <div class="cn-svc">Svc ${(m[name].service_level*100).toFixed(1)}% · AvgInv ${m[name].mean_inventory}</div>
    </div>`).join('');
  bar.innerHTML = `
    <div><div class="cost-total-label">Total System Cost</div>
    <div class="cost-total">$${meta.total_system_cost.toLocaleString()}</div></div>
    ${nodeHtml}`;
}

function renderPeriodNav(h, interval) {
  const div = document.getElementById('pnavBtns');
  div.innerHTML = '';
  SNAPS.forEach((t,i) => {
    const b = document.createElement('button');
    b.className = 'pb' + (i===0?' active':'');
    b.textContent = 'T='+t;
    b.onclick = () => {
      document.querySelectorAll('.pb').forEach(x=>x.classList.remove('active'));
      b.classList.add('active');
      showSnap(t, h);
    };
    div.appendChild(b);
  });
}

function showSnap(t, h) {
  document.getElementById('snapT').textContent = 'Period ' + t;
  document.getElementById('snapD').textContent = (h.demand[t]||0).toFixed(1);
  const grid = document.getElementById('ecGrid');
  grid.innerHTML = '';
  const MAX = {inv:60, bl:40, ord:29, ship:29, pipe:60, cost:400};
  NODES.forEach((name,i) => {
    const inv  = h.invs[name][t]||0;
    const bl   = h.backlogs[name][t]||0;
    const ord  = h.orders[name][t]||0;
    const ship = h.shipments[name][t]||0;
    const pipe = h.pipeline[name][t]||0;
    const cost = h.costs[name][t]||0;
    const bar  = (v,max,col)=>`<div class="mbar"><div class="mbar-fill" style="width:${Math.min(100,v/max*100)}%;background:${col}"></div></div>`;
    grid.innerHTML += `<div class="ec ${NC[i]}">
      <div class="ec-name">${name}</div>
      <div class="mrow"><div class="mlab">Inventory</div><div class="mval v-inv">${inv.toFixed(1)}</div>${bar(inv,MAX.inv,'var(--grn)')}</div>
      <div class="mrow"><div class="mlab">Backlog</div><div class="mval v-bl">${bl.toFixed(1)}</div>${bar(bl,MAX.bl,'var(--red)')}</div>
      <div class="mrow"><div class="mlab">Order Placed</div><div class="mval v-ord">${ord}</div>${bar(ord,MAX.ord,'var(--dem)')}</div>
      <div class="mrow"><div class="mlab">Shipped Out</div><div class="mval v-ship">${ship.toFixed(1)}</div>${bar(ship,MAX.ship,'#90caf9')}</div>
      <div class="mrow"><div class="mlab">Pipeline</div><div class="mval v-pipe">${pipe.toFixed(1)}</div>${bar(pipe,MAX.pipe,'var(--m)')}</div>
      <div class="mrow"><div class="mlab">Period Cost</div><div class="mval v-cost">$${cost.toFixed(1)}</div>${bar(cost,MAX.cost,'#ffa726')}</div>
    </div>`;
  });
}

// ── Canvas charts ──────────────────────────────────────────────
function drawLine(canvasId, datasets, T) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.offsetWidth||600, H = 180;
  canvas.width = W*devicePixelRatio; canvas.height = H*devicePixelRatio;
  canvas.style.height = H+'px';
  ctx.scale(devicePixelRatio, devicePixelRatio);
  const pad = {t:8,r:10,b:32,l:46};
  const cw = W-pad.l-pad.r, ch = H-pad.t-pad.b;

  ctx.fillStyle='#0f1220'; ctx.fillRect(0,0,W,H);

  // Downsample
  const step = Math.max(1, Math.floor(T/250));
  const pts = []; for(let i=0;i<T;i+=step) pts.push(i);

  const allV = datasets.flatMap(d=>pts.map(i=>d.data[i]||0));
  const yMin = Math.min(0,...allV), yMax = Math.max(...allV)*1.08||1;

  // Grid
  ctx.strokeStyle='#1c2840'; ctx.lineWidth=1;
  for(let g=0;g<=4;g++){
    const y=pad.t+ch-ch*g/4;
    ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(pad.l+cw,y);ctx.stroke();
    ctx.fillStyle='#4a6080';ctx.font='9px IBM Plex Mono,monospace';ctx.textAlign='right';
    ctx.fillText(Math.round(yMin+(yMax-yMin)*g/4),pad.l-4,y+3);
  }
  // X labels
  ctx.fillStyle='#4a6080';ctx.font='9px IBM Plex Mono,monospace';ctx.textAlign='center';
  const xn=Math.min(8,pts.length);
  for(let i=0;i<xn;i++){
    const idx=Math.round(i*(pts.length-1)/(xn-1));
    ctx.fillText(pts[idx],pad.l+idx/(pts.length-1)*cw,H-pad.b+12);
  }
  // Lines
  datasets.forEach(ds=>{
    ctx.strokeStyle=ds.color; ctx.lineWidth=ds.w||1.5; ctx.globalAlpha=ds.a||0.85;
    ctx.beginPath();
    pts.forEach((t,i)=>{
      const x=pad.l+i/(pts.length-1||1)*cw;
      const y=pad.t+ch-ch*(( ds.data[t]||0)-yMin)/(yMax-yMin);
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
    });
    ctx.stroke(); ctx.globalAlpha=1;
  });
  // Legend
  let lx=pad.l;
  datasets.forEach(ds=>{
    ctx.fillStyle=ds.color; ctx.fillRect(lx,H-9,12,6);
    ctx.fillStyle='#cdd6f4'; ctx.font='9px DM Sans,sans-serif'; ctx.textAlign='left';
    ctx.fillText(ds.label||'',lx+14,H-3);
    lx+=ctx.measureText(ds.label||'').width+26;
  });
}

function renderCharts(h, T) {
  const colors = ['var(--r)','var(--w)','var(--d)','var(--m)'];
  const mkDS = (key) => NODES.map((n,i)=>({label:n,data:h[key][n],color:colors[i]}));
  drawLine('cOrders',
    [{label:'Demand',data:h.demand,color:'var(--dem)',w:2},
     ...NODES.map((n,i)=>({label:n,data:h.orders[n],color:colors[i],w:1.2}))], T);
  drawLine('cInv',   mkDS('invs'),     T);
  drawLine('cBl',    mkDS('backlogs'), T);
  drawLine('cShip',  mkDS('shipments'),T);
}

function renderTable(h) {
  const tbody = document.getElementById('tBody');
  tbody.innerHTML = '';
  SNAPS.forEach(t => {
    const dem = h.demand[t]||0;
    let sys=0, row=`<td>T=${t}</td><td style="color:var(--dem)">${dem.toFixed(1)}</td>`;
    NODES.forEach(name=>{
      const cost=h.costs[name][t]||0; sys+=cost;
      row+=`<td>${(h.invs[name][t]||0).toFixed(1)}</td>
            <td style="color:var(--red)">${(h.backlogs[name][t]||0).toFixed(1)}</td>
            <td>${h.orders[name][t]||0}</td>
            <td>${(h.shipments[name][t]||0).toFixed(1)}</td>
            <td style="color:#ffa726">${cost.toFixed(1)}</td>`;
    });
    row+=`<td style="color:#ffa726;font-weight:700">${sys.toFixed(1)}</td>`;
    tbody.innerHTML+=`<tr>${row}</tr>`;
  });
}

window.addEventListener('resize',()=>{
  if(SIM) renderCharts(SIM.history, SIM.history.demand.length);
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
