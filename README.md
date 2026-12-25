![VoltEdge: energy monitoring, anomaly detection and ESG reporting](docs/assets/readme-banner.png)

# VoltEdge — Enterprise Energy Intelligence Platform

> Real-time energy monitoring, ML anomaly detection, causal AI root-cause analysis, and ESG reporting that supports CSRD — built for multi-site industrial and commercial operations.

**Built by [Shaz Moghaddam](https://shazmoghaddam.github.io) · [GitHub](https://github.com/ShazMoghaddam) · [LinkedIn](https://www.linkedin.com/in/shazmoghaddam/)**

---

## What it does

VoltEdge gives energy managers and sustainability leads a single platform to:

- **Monitor** energy consumption across all sites in real time
- **Detect anomalies** automatically using an isolation-forest model trained on each site's baseline
- **Explain anomalies** using a causal AI graph that identifies root causes with quantified causal strength scores
- **Report** Scope 2 emissions (location and market-based), GRI 302-1, and carbon intensity, to support CSRD reporting
- **Ask questions** in plain English via the AI assistant ("What caused the spike on LONDON-FACTORY-01 last Thursday?")
- **Export** consumption and emissions data as CSV for auditors and finance teams

---

## Screenshots

| Portfolio and anomalies | ESG & carbon | AI assistant |
|---|---|---|
| ![Portfolio](docs/screenshots/portfolio.png) | ![ESG](docs/screenshots/esg.png) | ![AI](docs/screenshots/ai.png) |

---

## Tech stack

| Layer | Technology |
|---|---|
| Dashboard | Plotly Dash 4, Bootstrap 5, Bootstrap Icons |
| API | FastAPI, Uvicorn |
| ML — anomaly | Scikit-learn isolation forest |
| ML — forecasting | Gradient boosting (scikit-learn) |
| ML — causal AI | PC algorithm (NetworkX) + root-cause analyser |
| Data persistence | SQLite (demo) / PostgreSQL-ready |
| AI assistant | Anthropic Claude (direct mode — no API server required) |
| Auth | JWT + RBAC |
| Language | Python 3.11 |

---

## Running locally

### Prerequisites

- Python 3.11+
- macOS or Linux (Windows via WSL)

### Setup

```bash
git clone https://github.com/Moghaddam-Labs/voltedge.git
cd voltedge
pip install -r requirements.txt
pip install -e .
```

### Start the dashboard

```bash
PYTHONPATH=$(pwd) python3 voltedge/dashboard/app.py
```

Open `http://localhost:8050` in your browser.

The first run seeds a 90-day SQLite database (8,640 hourly readings across 4 demo sites) and pre-warms the anomaly detection models. This takes approximately 5–10 seconds. Subsequent runs start instantly.

### Enable the AI assistant (optional)

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
PYTHONPATH=$(pwd) python3 voltedge/dashboard/app.py
```

The assistant reads the same database as the dashboard, so its answers match the charts. Anthropic charges your key for each question. To use a different Claude model, set `VOLTEDGE_AI_MODEL` (the default is `claude-sonnet-5-6`).

> **Putting VoltEdge online?** With a key set, anyone who can open the dashboard can ask questions, and each one is charged to you. Set a monthly spending limit in the [Claude Console](https://platform.claude.com) first, or leave the key out.

Without the API key the rest of the platform works fully — the AI assistant page shows setup instructions instead of a chat interface.

### Run the test suite

```bash
python3 -m pytest tests/ \
  --ignore=tests/test_models/test_lstm \
  --ignore=tests/test_models/test_lstm_forecaster.py \
  -q
```

900+ tests, ~65 seconds on Apple Silicon M-series.

---

## Deployment

### Railway (recommended)

1. The repo lives at [github.com/Moghaddam-Labs/voltedge](https://github.com/Moghaddam-Labs/voltedge)
2. Connect repo to [Railway](https://railway.app)
3. Railway auto-detects `railway.json` and deploys
4. Optionally set `ANTHROPIC_API_KEY` in Railway environment variables

### Render

1. Push to GitHub
2. Create a new Web Service on [Render](https://render.com)
3. Point to repo — Render reads `render.yaml` automatically
4. Set `ANTHROPIC_API_KEY` in environment variables if needed

Both platforms provide a public URL on deploy. Cold start is approximately 30–60 seconds on free tiers.

---

## Project structure

<!-- bezel-diagram:start -->
<!-- Written by Bezel Diagram. Change bezel-diagram.yml instead of this part, or your edits will be lost. -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diagram-dark.svg">
  <img src="docs/assets/diagram-light.svg" alt="Diagram of how VoltEdge fits together. 9 parts of the repo in 4 groups: Energy data, Analysis, What people use and Checks. Outside the repo: Energy managers and Claude. The main path goes from Demo data to Energy database, then Data preparation, then Anomaly detector, then Root-cause analysis, then Dashboard, then Energy managers.">
</picture>

<details>
<summary><strong>About this diagram</strong></summary>

Watches energy use across several sites, spots anomalies and explains what caused them.

**Repo:** [VoltEdge](<https://github.com/Moghaddam-Labs/voltedge>)<br>
**Built with:** Python, Plotly Dash, scikit-learn<br>
**Made by:** Shaz Moghaddam<br>
**Last checked by a person:** 25 December 2026

**In words**

9 parts of the repo in 4 groups: Energy data, Analysis, What people use and Checks. Outside the repo: Energy managers and Claude. The main path goes from Demo data to Energy database, then Data preparation, then Anomaly detector, then Root-cause analysis, then Dashboard, then Energy managers.

- **Energy data:** Demo data (code that runs), Energy database (stored data), Data preparation (code that runs)
- **Analysis:** Anomaly detector (code that runs), Root-cause analysis (code that runs), Demand forecast (code that runs)
- **What people use:** Dashboard (something to read), AI assistant (code that runs)
- **Checks:** CI checks (automation)

**Every arrow, with its proof** (the main path is in bold)

| From | What happens | To | Proof in the code |
|---|---|---|---|
| Demo data | **adds 90 days** | Energy database | [<code>voltedge/db/seeder.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/db/seeder.py)<br><code>session.bulk&#95;save&#95;objects(batch)</code> |
| Energy database | **gives readings** | Data preparation | [<code>voltedge/dashboard/callbacks/&#95;&#95;init&#95;&#95;.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/callbacks/__init__.py)<br><code>raw = load&#95;site&#95;readings(site&#95;id, hours)</code> |
| Data preparation | **gives clean data** | Anomaly detector | [<code>voltedge/models/anomaly/cache.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/models/anomaly/cache.py)<br><code>df = EnergyTransformer().transform(raw)</code> |
| Anomaly detector | **flags anomalies** | Root-cause analysis | [<code>voltedge/dashboard/callbacks/&#95;&#95;init&#95;&#95;.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/callbacks/__init__.py)<br><code>graph = CausalGraphBuilder(min&#95;samples=48).build(anom&#95;df, site&#95;id)</code> |
| Root-cause analysis | **explains the cause** | Dashboard | [<code>voltedge/dashboard/callbacks/&#95;&#95;init&#95;&#95;.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/callbacks/__init__.py)<br><code>return causal&#95;insight&#95;body(report.narrative, recommendation), {&#34;display&#34;: &#34;block&#34;}</code> |
| Dashboard | **shows what&#39;s going on** | Energy managers | [<code>README.md</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/README.md)<br><code>VoltEdge gives energy managers and sustainability leads a single platform to:</code> |
| Data preparation | gives clean data | Demand forecast | [<code>voltedge/dashboard/callbacks/&#95;&#95;init&#95;&#95;.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/callbacks/__init__.py)<br><code>metrics = forecaster.train(df)</code> |
| Demand forecast | predicts 24 hours | Dashboard | [<code>voltedge/dashboard/callbacks/&#95;&#95;init&#95;&#95;.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/callbacks/__init__.py)<br><code>forecast&#95;df = forecaster.predict(df)</code> |
| Dashboard | passes questions on | AI assistant | [<code>voltedge/dashboard/ai&#95;panel.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/dashboard/ai_panel.py)<br><code>answer, new&#95;sid = direct&#95;chat(user&#95;text.strip(), session&#95;id)</code> |
| Energy database | gives readings | AI assistant | [<code>voltedge/ai/direct.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/ai/direct.py)<br><code>store = DatabaseStore()</code> |
| AI assistant | asks | Claude | [<code>voltedge/ai/assistant.py</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/voltedge/ai/assistant.py)<br><code>API&#95;URL = &#34;https&#58;//api.anthropic.com/v1/messages&#34;</code> |
| CI checks | tests | Dashboard | [<code>.github/workflows/ci.yml</code>](https://github.com/Moghaddam-Labs/voltedge/blob/HEAD/.github/workflows/ci.yml)<br><code>pytest tests/</code> |

</details>
<!-- bezel-diagram:end -->

Drawn by [Bezel Diagram](https://github.com/ShazMoghaddam/bezel-diagram) from
[`bezel-diagram.yml`](bezel-diagram.yml), with a line of code behind every arrow.

```
voltedge/
├── ai/              — AI assistant (Claude integration, tool executor)
├── api/             — FastAPI REST API
├── causal/          — PC-algorithm causal graph, root-cause analyser, counterfactuals
├── dashboard/       — Plotly Dash UI (layouts, callbacks, assets)
│   └── assets/      — voltedge.css (full design system)
├── db/              — SQLite models, seeder, loader
├── esg/             — ESG metrics, PDF report generator
├── ingestion/       — MQTT connector, simulators
├── models/
│   ├── anomaly/     — Isolation forest + in-memory cache
│   └── forecasting/ — GBM demand forecaster
├── processing/      — Feature engineering transformer
├── rbac/            — Role-based access control, SOC 2 audit trail
└── streaming/       — WebSocket broker, event hub, live simulator
tests/               — 900+ tests across all modules
```

---

## Demo sites

The platform ships with 90 days of pre-seeded data for four realistic demo sites:

| Site | Type | Profile |
|---|---|---|
| LONDON-FACTORY-01 | Industrial factory | Strong weekday peaks at 10:00 and 14:00, low weekends |
| DUBAI-OFFICE-01 | Commercial office | Sun–Thu work week, high cooling load |
| ROTTERDAM-WAREHOUSE-01 | Logistics warehouse | Extended operating hours, flat load profile |
| FRANKFURT-DC-01 | Data centre | Flat 24/7 baseload, very low variance |

Each site has 4 deliberate anomaly events seeded across the 90-day window for demonstration purposes.

The anomaly detector is evaluated on 30 days of unseen data across all four sites: it catches 94% of planted anomalies. See [docs/ANOMALY_EVALUATION.md](docs/ANOMALY_EVALUATION.md) for the method and results.

---

## Licence

Proprietary. All rights reserved. The source is published for viewing only; see
[LICENSE](LICENSE). For commercial licensing, get in touch.

---

## Author

Designed and developed by **Shaz Moghaddam** · London

- 🌐 [shazmoghaddam.github.io](https://shazmoghaddam.github.io)
- 💼 [linkedin.com/in/shazmoghaddam](https://www.linkedin.com/in/shazmoghaddam/)
- 🐙 [github.com/ShazMoghaddam](https://github.com/ShazMoghaddam)
