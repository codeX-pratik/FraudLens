export type GuideItem = {
  section: string;
  meaning: string;
  howToUse: string;
};

export type PageGuideConfig = {
  title: string;
  summary: string;
  items: GuideItem[];
  tip?: string;
};

export type PageGuideKey =
  | "overview"
  | "dataset"
  | "detect"
  | "batch"
  | "explain"
  | "laboratory"
  | "monitoring"
  | "settings";

export const PAGE_GUIDES: Record<PageGuideKey, PageGuideConfig> = {
  overview: {
    title: "Overview Dashboard Guide",
    summary:
      "A real-time snapshot combining your active dataset statistics, evaluated ML model scores, and live session predictions.",
    items: [
      {
        section: "Primary KPIs (Top Row)",
        meaning:
          "Counts directly from the active dataset: total transactions, true fraud vs. legitimate labels, prevalence %, and Amount statistics in unit-neutral currency units.",
        howToUse:
          "Use the low fraud prevalence (~0.17% on the full dataset) to remind yourself why accuracy is misleading here.",
      },
      {
        section: "Live Session Strip",
        meaning:
          "Tracks predictions scored since the backend started, how many were flagged, and median/P95 single-transaction latency.",
        howToUse:
          "Run a check in Fraud Detection or upload a CSV in Batch Prediction to see these update live (resets on restart).",
      },
      {
        section: "Model Performance Chart",
        meaning:
          "Compares supervised models on the untouched 20% test split using Average Precision (AP, emerald) vs. trapezoidal PR-AUC (amber).",
        howToUse:
          "Favor higher AP — it penalizes false positives heavily when fraud is rare and avoids optimistic ROC-AUC illusions.",
      },
      {
        section: "Fraud Incidence Over Elapsed Time",
        meaning:
          "Counts fraud cases binned by Time (elapsed seconds from the first record in the dataset, spanning ~48 hours).",
        howToUse:
          "Notice clusters across elapsed windows — remember this is elapsed time, not clock time or hour-of-day.",
      },
      {
        section: "Recent Prediction Activity",
        meaning:
          "In-memory ring buffer showing your latest single-transaction scores, score type, risk tier, and inference speed.",
        howToUse:
          "Click 'Go to Fraud Detection' when empty to populate live entries immediately.",
      },
    ],
    tip: "Start by checking Dataset Explorer, run a preset in Fraud Detection, then inspect its drivers in Explainable AI.",
  },
  dataset: {
    title: "Dataset Explorer Guide",
    summary:
      "Inspect data quality, class imbalance, duplicate records, and correlations before training or evaluating models.",
    items: [
      {
        section: "Upload CSV Dataset",
        meaning:
          "Streams and validates any CSV against the canonical 30 features (Time, V1–V28, Amount) plus binary Class (0/1). Quoted '\"0\"'/'\"1\"' strings are cast cleanly.",
        howToUse:
          "Upload a labeled CSV to explore it here and optionally train on it in Model Laboratory (max 10 MB on the cloud demo; 50 MB locally).",
      },
      {
        section: "Quality & Duplicate KPIs",
        meaning:
          "Shows total rows, fraud class count/%, exact duplicates (including how many involve fraud), and total missing values.",
        howToUse:
          "Duplicates are audited first rather than blindly deleted — choose audit_only or remove_exact in Model Laboratory.",
      },
      {
        section: "Amount Distribution Histogram",
        meaning:
          "Shows transaction counts clipped at the 99th percentile so extreme outliers do not flatten the rest of the chart.",
        howToUse:
          "Check the card description for exact min, median, P99, and max values in dataset currency units.",
      },
      {
        section: "Top Correlations with Class",
        meaning:
          "Linear Pearson correlation between each feature and fraud (red = positive, emerald = negative).",
        howToUse:
          "Strong correlations like V14, V10, and V12 are helpful signals, though tree models also capture non-linear patterns.",
      },
      {
        section: "Sample Records Preview",
        meaning:
          "First 25 validated rows showing Time, Amount, key PCA components (V1–V17), and Class label badge.",
        howToUse:
          "Verify column parsing, numeric formatting, and Class labels look right after uploading a new CSV.",
      },
    ],
    tip: "Missing values are never dropped silently — they are imputed inside the CV pipeline using training-fold medians to prevent leakage.",
  },
  detect: {
    title: "Fraud Detection Guide",
    summary:
      "Score a single credit card transaction with the active model and jump straight to its SHAP explanation.",
    items: [
      {
        section: "Load Held-Out Presets",
        meaning:
          "Top buttons load real test-split examples: Legitimate (low risk), Borderline (near the decision threshold), and Fraud.",
        howToUse:
          "Use these to test realistic PCA vectors without manually typing 28 anonymized V1–V28 numbers.",
      },
      {
        section: "Transaction Features Form",
        meaning:
          "Highlights Time (elapsed seconds) and Amount (dataset units), keeping V1–V28 inside a collapsible grid.",
        howToUse:
          "Expand 'PCA Components (V1–V28)' to inspect or tweak individual anonymized components; invalid inputs are caught by Zod validation.",
      },
      {
        section: "Prediction Assessment Card",
        meaning:
          "Displays fraud probability (or normalized anomaly score for Isolation Forest), binary prediction (0/1), risk tier, and calibration badge.",
        howToUse:
          "Compare the score against the displayed Decision Threshold and check if a manual threshold override badge is active.",
      },
      {
        section: "Explain with SHAP Button",
        meaning:
          "Saves the current transaction into session storage and jumps to the Explainable AI local waterfall view.",
        howToUse:
          "Use this on borderline or surprising fraud alerts to see which features pushed the model's score up or down.",
      },
    ],
    tip: "A 'Calibrated' badge means Platt sigmoid scaling was applied so scores align closer to empirical probabilities.",
  },
  batch: {
    title: "Batch Prediction Guide",
    summary:
      "Score hundreds or thousands of transactions at once from a CSV file, check data drift, and export results immediately.",
    items: [
      {
        section: "CSV Upload & Validation",
        meaning:
          "Accepts any CSV with Time, V1–V28, and Amount (Class is optional and ignored during scoring). Rejects malformed files with exact column errors.",
        howToUse:
          "Click 'Sample CSV (60 rows)' if you don't have a file handy, then upload it to get bulk predictions, drift stats, and a downloadable CSV (max 10 MB on the cloud demo).",
      },
      {
        section: "Batch Summary KPIs",
        meaning:
          "Shows total processed rows, predicted fraud/anomalous count & rate, predicted legitimate count, latency, and standalone batch drift status.",
        howToUse:
          "Compare the flagged rate against expected dataset prevalence (~0.17% on natural traffic) to spot threshold or drift issues.",
      },
      {
        section: "Risk Distribution Chart",
        meaning:
          "Breaks the batch into LOW/MEDIUM/HIGH/CRITICAL (or NORMAL/ELEVATED/ANOMALOUS/SEVERE for Isolation Forest).",
        howToUse:
          "High volume in MEDIUM/HIGH often points to either an aggressive threshold or shifting input distributions.",
      },
      {
        section: "Prediction Preview & Download",
        meaning:
          "Displays up to 100 preview rows; the full scored file is streamed via 'Download Predictions CSV'.",
        howToUse:
          "Download immediately — because deployment filesystems are ephemeral, batch exports are temporary and cleared on restart.",
      },
    ],
    tip: "Batch uploads compute a standalone drift snapshot without polluting your rolling single-prediction monitoring buffer.",
  },
  explain: {
    title: "Explainable AI (SHAP) Guide",
    summary:
      "Understand both what drives the model overall (Global Summary) and why it scored one specific transaction the way it did (Local Waterfall).",
    items: [
      {
        section: "Causation Caveat Banner",
        meaning:
          "SHAP attributes mathematical feature contributions to the model's output based on training correlations.",
        howToUse:
          "Treat contributions as diagnostic model signals — never as proof that a feature caused fraud in the real world.",
      },
      {
        section: "Global Mean |SHAP| Bar Chart",
        meaning:
          "Ranks the top 15 features by average absolute impact across 300 held-out transactions (computed offline at training time).",
        howToUse:
          "Use this to verify the model relies on sensible signals (e.g., V14, V4, V12) rather than spurious noise.",
      },
      {
        section: "SHAP Beeswarm Scatter",
        meaning:
          "Shows direction and spread per feature: red = high feature value, emerald = low feature value; right of 0 increases risk.",
        howToUse:
          "For example, low (negative) V14 values appearing far to the right mean unusually low V14 pushes risk sharply higher.",
      },
      {
        section: "Local Waterfall & Raw vs. Calibrated Cards",
        meaning:
          "Breaks one transaction into Base Value + each feature's push (red = higher risk, emerald = lower risk) summing to Raw Base Model Output.",
        howToUse:
          "When Platt calibration is enabled, both raw base output and calibrated probability appear side-by-side because SHAP explains the base estimator before calibration.",
      },
    ],
    tip: "When Isolation Forest is active, contributions explain tree path-length anomaly scores rather than fraud probabilities.",
  },
  laboratory: {
    title: "Model Laboratory Guide",
    summary:
      "Train background experiments, compare compatible model runs honestly, inspect curves, and optimize thresholds using configurable cost assumptions.",
    items: [
      {
        section: "Compatible Group Selector",
        meaning:
          "Groups evaluations strictly by (dataset_hash, split_strategy, duplicate_mode) so incompatible runs are never mixed.",
        howToUse:
          "Switch groups here when comparing separate experiments (e.g. stratified vs. chronological or audit_only vs. remove_exact).",
      },
      {
        section: "Supervised Leaderboard",
        meaning:
          "Ranks supervised models by Average Precision (AP) alongside trapezoidal PR-AUC, ROC-AUC, Precision, Recall, F1, Brier score, latency, and artifact size.",
        howToUse:
          "Click any row to inspect its curves below, or click 'Set Active' to hot-load that single model into RAM for predictions.",
      },
      {
        section: "PR, ROC & Reliability Curves",
        meaning:
          "PR shows precision vs. recall under extreme imbalance; ROC shows TPR vs. FPR; Reliability compares predicted probability vs. actual positive rate (lower Brier = better).",
        howToUse:
          "Watch how a model with strong ROC-AUC can still have weak AP — always inspect PR first for fraud detection.",
      },
      {
        section: "Threshold & Cost Explorer Slider",
        meaning:
          "Explores out-of-fold validation predictions (never test labels) to show live Precision, Recall, F1, FP/FN counts, and estimated cost.",
        howToUse:
          "Adjust the slider or jump to F1 Opt / Cost Opt. Remember Amount is a configurable proxy in unit-neutral units, not confirmed USD loss.",
      },
      {
        section: "Isolation Forest Panel",
        meaning:
          "Separated intentionally because Isolation Forest ignores Class labels during fitting.",
        howToUse:
          "Metrics shown against held-out Class are reference-only; its output is an anomaly score, not a fraud probability.",
      },
      {
        section: "Background Training Launcher",
        meaning:
          "Starts a single non-blocking training thread with your chosen models, split, duplicate mode, imbalance method (class weights or per-fold SMOTE), and calibration.",
        howToUse:
          "Predictions continue working while training runs. Keep auto-promote off if you want to inspect metrics before switching the active model.",
      },
    ],
    tip: "Start with model-native class weights (fast & reliable), then compare against SMOTE as an explicit experiment.",
  },
  monitoring: {
    title: "Model Monitoring Guide",
    summary:
      "Track serving health, prediction latency, output distributions, and statistical input drift — honestly without faking live accuracy.",
    items: [
      {
        section: "Ground-Truth Limitation Banner",
        meaning:
          "Live accuracy, precision, and recall cannot be monitored continuously because true fraud labels arrive days or weeks later (chargebacks).",
        howToUse:
          "Rely on latency, score distributions, and input feature drift (PSI/KS) as early warning signals until labeled feedback arrives.",
      },
      {
        section: "Latency & Session KPIs",
        meaning:
          "Reports active model name/size, P50/P95 single-request latency, total predictions, and latest drift severity.",
        howToUse:
          "Watch P95 latency for slowdowns after switching to a heavier model like Random Forest.",
      },
      {
        section: "PSI & Exact Two-Sample KS-Test Table",
        meaning:
          "Compares incoming features to the training reference deciles (PSI) and a compact 1,000-row reservoir sample (exact KS-test). Requires 25+ samples.",
        howToUse:
          "PSI < 0.10 = stable, 0.10–0.25 = moderate shift, >= 0.25 = significant shift. Small KS p-values (< 0.05) confirm distribution change.",
      },
      {
        section: "Distribution Shift Chart",
        meaning:
          "Plots reference decile proportions (slate) vs. incoming batch proportions (amber) for the most drifted feature.",
        howToUse:
          "Upload a batch CSV (25+ rows) in Batch Prediction to populate a real drift comparison here immediately.",
      },
    ],
    tip: "All monitoring buffers are stored in RAM (database-free) and reset cleanly when the backend server restarts.",
  },
  settings: {
    title: "Settings Guide",
    summary:
      "Tune decision threshold policy, risk-tier boundaries, unit-neutral cost assumptions, and the single active model loaded in RAM.",
    items: [
      {
        section: "Threshold Mode & Manual Override",
        meaning:
          "Choose f1_optimal (model OOF F1 peak), cost_optimal (computed live from your cost assumptions below), or manual (custom 0–1 cutoff).",
        howToUse:
          "Switching active models preserves your chosen mode automatically — adopt cost_optimal to align alerts with review capacity.",
      },
      {
        section: "Risk Tier Cutoffs",
        meaning:
          "Defines LOW / MEDIUM / HIGH / CRITICAL probability boundaries (must satisfy LOW < MEDIUM < HIGH).",
        howToUse:
          "Keep risk tiers distinct from the binary decision threshold; a manual threshold override badge appears if they diverge.",
      },
      {
        section: "Unit-Neutral Cost Assumptions",
        meaning:
          "Sets the currency label (default 'units'), FP review cost, and FN loss mode (transaction Amount × multiplier or fixed cost per missed fraud).",
        howToUse:
          "Saving recomputes live cost-optimal thresholds across Model Laboratory instantly — no retraining needed.",
      },
      {
        section: "Active Served Model & Environment",
        meaning:
          "Hot-switches which single Joblib artifact lives in memory (for 512 MB cloud safety) and shows the live API base URL & online status.",
        howToUse:
          "Switch between XGBoost, Random Forest, Logistic Regression, Decision Tree, or Isolation Forest to compare live behavior.",
      },
    ],
    tip: "Settings persist to backend/artifacts/settings.json so your preferences survive restarts locally.",
  },
};
