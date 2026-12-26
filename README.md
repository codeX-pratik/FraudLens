# FraudLens — Explainable Credit Card Fraud Detection System

**FraudLens** is a production-style, database-free, full-stack machine learning workbench for credit card fraud detection and risk intelligence. It processes the real **284,807-row** European Credit Card Fraud Detection dataset (`dataset/creditcard.csv`), trains five classical ML models with leakage-free imbalance handling, provides live **SHAP** explanations, monitors input drift (**PSI + exact KS-test**), and pairs a **FastAPI** backend with an editorial light-mode **Next.js** interface.

No static dashboard. No hardcoded ML metrics. No database required.

---

## Table of Contents

- [Highlights](#highlights)
- [Model Benchmarks (Real Test Set)](#model-benchmarks-real-test-set)
- [Application Pages](#application-pages)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Quickstart](#local-quickstart)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Testing & Verification](#testing--verification)
- [Deployment (Render, Vercel, Docker)](#deployment-render-vercel-docker)
- [Honest Limitations & Caveats](#honest-limitations--caveats)
- [Documentation](#documentation)

---

## Highlights

- **Real, leakage-free ML pipeline:** Flat `imblearn.pipeline.Pipeline` runs feature engineering, median imputation, `RobustScaler`, and optional `SMOTE` strictly inside each CV training fold. Thresholds are optimized over **all unique out-of-fold validation probabilities** — never test labels.
- **5 ML algorithms:** Logistic Regression, Decision Tree, Random Forest, XGBoost (default active model), and Isolation Forest (strictly separated as unsupervised anomaly detection).
- **Honest evaluation:** Reports **both Average Precision (AP) and trapezoidal PR-AUC** alongside ROC-AUC, Precision, Recall, F1, Brier score, calibration reliability curves, latency per 1k rows, and artifact size.
- **Explainable AI (SHAP):** Offline global mean `|SHAP|` + beeswarm scatter (300 held-out rows) and live per-transaction explanations targeting the **base estimator before Platt calibration** (raw vs. calibrated output shown side-by-side).
- **Database-free & cloud-conscious:** CSV + JSON + Joblib storage. The complete production inference bundle (model + base SHAP model + global SHAP + PSI quantiles + 1,000-row KS reservoir sample) is **0.99 MB** (`1,013.52 KB`).
- **Interactive light-mode UI:** Editorial landing page with a live inference sandbox, 8 connected workbench pages, collapsible **Page Guides** on every route, PCA what-if sensitivity sliders, live confusion matrix, clickable drift plots, and animated risk gauges.

---

## Model Benchmarks (Real Test Set)

Trained locally on the full **284,807-row** `dataset/creditcard.csv` (492 fraud, 0.1727% prevalence; 1,081 exact duplicates audited including 19 involving fraud). Stratified 80/20 split, `seed=42`, `duplicate_mode=audit_only`, model-native class weighting, Platt sigmoid calibration, raw `Time` (elapsed seconds), untouched 20% test split:

| Model | AP (Headline) | Trapezoidal PR-AUC | ROC-AUC | F1 (OOF-optimal) | Mode |
| --- | ---: | ---: | ---: | ---: | --- |
| **XGBoost** *(packaged default)* | **0.86612** | 0.86594 | **0.97888** | **0.84043** | Supervised · Calibrated |
| **Random Forest** | **0.83691** | 0.83648 | 0.96005 | 0.82796 | Supervised · Calibrated |
| **Logistic Regression** | 0.71465 | 0.75921 | 0.97017 | 0.81443 | Supervised · Calibrated |
| **Decision Tree** | 0.63759 | 0.72851 | 0.93200 | 0.65306 | Supervised · Calibrated |
| *Isolation Forest* | *0.20361* | *0.28040* | *0.95432* | *0.30909* | *Unsupervised · ref. only* |

> **Why AP beats ROC-AUC & accuracy:** Predicting "legitimate" always achieves 99.83% accuracy. Meanwhile, Isolation Forest shows **0.9543 ROC-AUC** alongside **0.2036 AP**, and Decision Tree's trapezoidal PR-AUC (`0.7285`) sits **9.1 points** above AP (`0.6376`). Top global & fraud-preset SHAP drivers: **`V14`**, **`V4`**, **`V12`**.

---

## Application Pages

| Route | Page | What You Can Do |
| --- | --- | --- |
| `/` | **Landing Page** | Live inference sandbox (score held-out presets + top SHAP drivers), interactive benchmark metric switcher (`AP` / `PR-AUC` / `ROC-AUC` / `F1`), methodology, workbench index. |
| `/dashboard` | **Overview Dashboard** | Animated KPIs, metric-switching model chart (click to open Laboratory), elapsed-time fraud incidence, filterable session prediction activity. |
| `/dataset` | **Dataset Explorer** | Upload & validate CSVs, audit duplicates/missing values, amount histogram, filterable class correlations, sortable sample preview table. |
| `/detect` | **Fraud Detection** | Load held-out Legitimate / Borderline / Fraud presets, tweak `V14`/`V12`/`V10`/`V4` sliders, inspect live `RiskGauge` & threshold, jump to SHAP. |
| `/batch` | **Batch Prediction** | Upload CSV for bulk scoring, filter/sort preview rows, click any row to inspect its `RiskGauge`, view batch drift snapshot, download CSV immediately. |
| `/explain` | **Explainable AI** | Global mean `|SHAP|` bar + beeswarm scatter; live local waterfall with search, direction filter, clickable Driver Inspector, raw vs. calibrated output. |
| `/laboratory` | **Model Laboratory** | Launch background training jobs (`POST /api/models/train`), switch compatible run groups, inspect PR/ROC/calibration curves, drag threshold slider with live confusion matrix & cost. |
| `/monitoring` | **Model Monitoring** | Active model metadata, P50/P95 latency, severity-filtered PSI + exact KS drift table, clickable distribution shift chart, honest ground-truth caveat. |
| `/settings` | **Settings** | Threshold mode (`f1_optimal` / `cost_optimal` / `manual`), live `RiskGauge` cutoff preview, unit-neutral cost rules, active RAM model switcher. |

---

## System Architecture

```mermaid
flowchart LR
    U["Browser"] --> FE["Next.js App Router (Vercel)<br/>Light Editorial UI"]
    FE -->|"REST / JSON + CSV"| BE["FastAPI Backend (Render / Docker)<br/>Single Model in RAM"]
    BE --> P["artifacts/production/<br/>(0.99 MB bundle)"]
    BE --> R["artifacts/runs/&lt;run_id&gt;/<br/>(MAX_RUNS=5)"]
    BE --> C["dataset_summary.json &amp; settings.json"]
    L["Local Laptop (24 GB RAM)<br/>creditcard.csv + train_initial.py"] -.->|"offline training &amp; package"| P
```

See [docs/architecture.md](docs/architecture.md) for full pipeline diagrams, module responsibilities, calibration vs. SHAP sequence, drift profiling, and scale-out notes.

---

## Tech Stack

- **Frontend:** Next.js 16 (App Router), TypeScript, Tailwind CSS v4, Recharts, Lucide React, TanStack Query, React Hook Form, Zod
- **Backend:** Python 3.12+ (tested locally on 3.14.11; Docker pins `python:3.12-slim`), FastAPI, Pydantic v2, Uvicorn
- **Machine Learning:** Pandas, NumPy, SciPy, Scikit-learn, XGBoost, Imbalanced-learn, SHAP, Joblib
- **Storage:** Database-free (CSV, JSON, Joblib, ephemeral temp files)
- **Deployment & Testing:** Docker, Docker Compose, Render, Vercel, pytest, httpx

---

## Project Structure

```text
FraudLens/
├── dataset/                # Place Kaggle creditcard.csv here (gitignored)
├── docs/
│   ├── architecture.md     # Deep technical architecture & diagrams
│   └── interview-story.md  # Pitch, STAR story & technical Q&A playbook
├── backend/
│   ├── app/                # FastAPI routes, Pydantic schemas, AppState
│   ├── ml/                 # schema, preprocessing, models, trainer, evaluator, explainer, drift, artifacts
│   ├── scripts/            # make_demo_sample.py, train_initial.py (staged CLI)
│   ├── data/               # Committed natural-prevalence preview CSV + held-out presets
│   ├── tests/              # pytest suite (16 tests on synthetic test fixture)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/app/            # Landing page + 8 connected App Router pages
│   ├── src/components/     # AppShell, UI primitives, PageGuide, RiskGauge, AnimatedNumber
│   ├── src/lib/            # Typed API client, schema types, page guide copy
│   ├── vercel.json
│   └── .env.example
├── docker-compose.yml
├── render.yaml
└── README.md
```

---

## Local Quickstart

### 1. Place the dataset
Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Save it to `dataset/creditcard.csv` (already gitignored).

### 2. Set up & train the Backend (offline, staged)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run staged training on `dataset/creditcard.csv` from the repository root:

```powershell
python backend/scripts/train_initial.py --stage baselines
python backend/scripts/train_initial.py --stage ensembles
python backend/scripts/train_initial.py --stage unsupervised
python backend/scripts/train_initial.py --stage finalize
python backend/scripts/train_initial.py --stage package
```

Optional flags: `--duplicate-mode remove_exact`, `--split chronological`, `--imbalance smote`, `--tune`, `--no-calibrate`.

Start FastAPI:

```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

### 3. Start the Frontend

```powershell
cd frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open **http://localhost:3000** (Landing Page) or **http://localhost:3000/dashboard** (Overview Dashboard).

---

## Environment Variables

FraudLens uses **no API keys or database credentials**. Both apps run locally with defaults even without `.env` files.

### Backend (`backend/.env` — automatically loaded if present)
```env
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
MAX_UPLOAD_MB=50
MAX_RUNS=5
PORT=8000
# Optional for Render artifact delivery:
# MODEL_ARTIFACT_URL=https://github.com/<user>/<repo>/releases/download/<tag>/production_bundle.zip
```

### Frontend (`frontend/.env.local`)
```env
NEXT_PUBLIC_API_URL=http://localhost:8000/api
```

---

## API Reference

| Method | Path | Description | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/api/health` | Service status, active model, preview flag, uptime | `200` |
| `POST` | `/api/dataset/upload` | Streamed CSV validation (`MAX_UPLOAD_MB`) + cache update | `200`, `400`, `413`, `422` |
| `GET` | `/api/dataset/summary` | Row counts, duplicates, missing values, histograms, correlations | `200`, `404` |
| `GET` | `/api/dataset/samples` | Real held-out Legitimate / Borderline / Fraud presets | `200`, `404` |
| `POST` | `/api/models/train` | Start single background training thread | `202`, `400`, `409` |
| `GET` | `/api/models/train/{job_id}` | Poll training stage, %, logs, and results | `200`, `404` |
| `GET` | `/api/models` | List retained models & active flag | `200` |
| `POST` | `/api/models/active` | Hot-switch single active model in RAM | `200`, `404` |
| `POST` | `/api/predict` | Single transaction scoring, risk tier, calibration & latency | `200`, `422`, `503` |
| `POST` | `/api/predict/batch` | Bulk CSV scoring, batch drift snapshot, temp CSV export | `200`, `400`, `413`, `422`, `503` |
| `GET` | `/api/predict/batch/{id}/download` | Stream downloadable scored CSV | `200`, `404` |
| `GET` | `/api/explain/global` | Pre-computed mean `|SHAP|` & sampled beeswarm JSON | `200`, `404`, `503` |
| `POST` | `/api/explain` | Live per-transaction SHAP contributions & disclaimer | `200`, `422`, `503` |
| `GET` | `/api/evaluate` | Compatible-group leaderboards, curves, live cost recomputation | `200`, `404` |
| `GET` | `/api/monitoring` | Latency P50/P95, prediction totals, PSI/KS drift | `200` |
| `GET/PUT` | `/api/settings` | Threshold policy, risk cutoffs, unit-neutral cost settings | `200`, `422` |

---

## Testing & Verification

```powershell
# Backend unit & API lifecycle tests (16 tests, synthetic fixture)
backend\.venv\Scripts\python.exe -m pytest backend\tests\ -v

# Frontend TypeScript check, ESLint & production build
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

---

## Deployment (Render, Vercel, Docker)

### Backend → Render (`render.yaml`)
Because `dataset/creditcard.csv` and `backend/artifacts/` are gitignored, deliver the compact **0.99 MB** production bundle explicitly:

1. Locally run `python backend/scripts/train_initial.py --stage package`.
2. Zip the contents of `backend/artifacts/production/` into `production_bundle.zip`.
3. Upload `production_bundle.zip` to a GitHub Release (or object storage) and set **`MODEL_ARTIFACT_URL`** on Render — **or** attach a Render Persistent Disk mounted at `/app/artifacts`.
4. Set **`CORS_ORIGINS`** to your Vercel production URL (e.g. `https://fraudlens.vercel.app`).
5. Health check path is `/api/health`.

### Frontend → Vercel (`frontend/vercel.json`)
1. Import the repository with Root Directory set to `frontend`.
2. Set **`NEXT_PUBLIC_API_URL`** to `https://<your-render-service>.onrender.com/api`.
3. Deploy.

### Docker Compose (local)
```bash
docker compose up --build
```

---

## Honest Limitations & Caveats

- **`Time` feature:** Represents elapsed seconds from the first transaction in the dataset (~48h span), **not** wall-clock time or hour of day.
- **`Amount` units:** Transaction `Amount` is unit-neutral and used as a configurable proxy in cost simulations — **not** assumed USD or confirmed fraud loss.
- **SHAP caveat:** SHAP attributes mathematical feature contributions to the model's output; **it does not prove causation.**
- **Monitoring caveat:** Live accuracy, precision, and recall are **not** continuously monitored because ground-truth fraud labels are unavailable at prediction time.
- **Ephemeral storage:** On free-tier cloud hosting, filesystems and RAM reset on restart; download batch prediction CSV exports immediately.

---

## Documentation

- [System Architecture](docs/architecture.md) — Mermaid diagrams, leakage-free pipeline, SHAP/calibration flow, drift math, and scale-out notes.
- [Interview Story & Q&A Playbook](docs/interview-story.md) — 30-second pitch, 2-minute STAR story, real numbers cheat sheet, and deep-dive technical Q&A.
