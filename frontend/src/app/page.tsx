"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ArrowRight, ArrowUpRight, Sparkles } from "lucide-react";

import { api } from "@/lib/api";
import type { LocalExplainResponse, PredictResponse } from "@/lib/types";
import { formatLatency, formatNumber, formatPct } from "@/lib/utils";
import { Badge, Button } from "@/components/ui/primitives";
import { AnimatedNumber, Reveal, RiskBadge, RiskGauge, SegmentedTabs } from "@/components/shared";

const WORKSPACE_INDEX = [
  { num: "01", name: "Overview Dashboard", href: "/dashboard", desc: "Live dataset totals, model AP vs. PR-AUC comparison, elapsed-time fraud incidence, and session activity." },
  { num: "02", name: "Dataset Explorer", href: "/dataset", desc: "Streamed CSV validation, duplicate & missing-value audit, amount histograms, and class correlations." },
  { num: "03", name: "Fraud Detection", href: "/detect", desc: "Score single transactions with held-out presets, live PCA sliders, risk gauge, and latency." },
  { num: "04", name: "Batch Prediction", href: "/batch", desc: "Bulk CSV scoring with filters, sorting, risk breakdown, drift snapshot, and instant CSV export." },
  { num: "05", name: "Explainable AI", href: "/explain", desc: "Global mean |SHAP| rankings, beeswarm spread, and interactive waterfall attribution inspector." },
  { num: "06", name: "Model Laboratory", href: "/laboratory", desc: "Non-blocking training jobs, compatible leaderboards, live confusion matrix, and cost slider." },
  { num: "07", name: "Model Monitoring", href: "/monitoring", desc: "P50/P95 latency, prediction distributions, clickable PSI & KS drift inspector, and label caveat." },
  { num: "08", name: "Settings", href: "/settings", desc: "Interactive threshold preview bar, risk-tier cutoffs, unit-neutral cost rules, and active model." },
];

type BenchMetric = "average_precision" | "pr_auc_trapezoid" | "roc_auc" | "f1";

export default function LandingPage() {
  const [benchMetric, setBenchMetric] = React.useState<BenchMetric>("average_precision");
  const [selectedPreset, setSelectedPreset] = React.useState<"legitimate" | "borderline" | "fraud">("fraud");
  const [liveScore, setLiveScore] = React.useState<PredictResponse | null>(null);
  const [liveExplain, setLiveExplain] = React.useState<LocalExplainResponse | null>(null);

  const summaryQ = useQuery({ queryKey: ["dataset-summary"], queryFn: api.datasetSummary });
  const evalQ = useQuery({ queryKey: ["evaluate"], queryFn: () => api.evaluate() });
  const healthQ = useQuery({ queryKey: ["health"], queryFn: api.health });
  const samplesQ = useQuery({ queryKey: ["dataset-samples"], queryFn: api.datasetSamples });

  const sandboxMut = useMutation({
    mutationFn: async (presetKey: "legitimate" | "borderline" | "fraud") => {
      const preset = samplesQ.data?.presets?.[presetKey];
      if (!preset) throw new Error("Preset unavailable");
      const [pred, exp] = await Promise.all([
        api.predictSingle(preset.features),
        api.explainLocal(preset.features),
      ]);
      return { pred, exp };
    },
    onSuccess: ({ pred, exp }) => {
      setLiveScore(pred);
      setLiveExplain(exp);
    },
  });

  const handlePresetPick = (key: "legitimate" | "borderline" | "fraud") => {
    setSelectedPreset(key);
    if (samplesQ.data?.presets?.[key]) {
      sandboxMut.mutate(key);
    }
  };

  // Auto-score fraud preset once presets load so the interactive card is alive immediately.
  const autoScored = React.useRef(false);
  React.useEffect(() => {
    if (!autoScored.current && samplesQ.data?.presets?.fraud && healthQ.data?.model_loaded) {
      autoScored.current = true;
      sandboxMut.mutate("fraud");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samplesQ.data, healthQ.data]);

  const summary = summaryQ.data;
  const supervised = evalQ.data?.selected_group?.supervised_models ?? [];
  const unsupervised = evalQ.data?.selected_group?.unsupervised_models ?? [];
  const bestModel = supervised[0] ?? null;

  const metricLabel: Record<BenchMetric, string> = {
    average_precision: "Average Precision (AP)",
    pr_auc_trapezoid: "Trapezoidal PR-AUC",
    roc_auc: "ROC-AUC",
    f1: "F1 Score",
  };

  const allModels = [...supervised, ...unsupervised].sort(
    (a, b) => (b.evaluation[benchMetric] ?? 0) - (a.evaluation[benchMetric] ?? 0)
  );

  return (
    <div className="min-h-screen bg-[var(--background)] text-[var(--foreground)]">
      {/* Top editorial bar */}
      <header className="sticky top-0 z-20 border-b border-[var(--border)] bg-[var(--background)]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6">
          <Link href="/" className="flex items-center gap-2">
            <span className="inline-block h-2 w-2 rounded-full bg-[var(--primary)] animate-live-dot" />
            <span className="font-display text-lg tracking-tight">FraudLens</span>
          </Link>

          <nav className="hidden md:flex items-center gap-6 text-xs text-[var(--muted-foreground)]">
            <a href="#benchmarks" className="hover:text-[var(--foreground)] transition-colors">
              Benchmarks
            </a>
            <a href="#methodology" className="hover:text-[var(--foreground)] transition-colors">
              Methodology
            </a>
            <a href="#workspace" className="hover:text-[var(--foreground)] transition-colors">
              Workbench
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <Link href="/detect" className="hidden sm:inline-flex">
              <Button variant="ghost" size="sm">
                Single check
              </Button>
            </Link>
            <Link href="/dashboard">
              <Button size="sm">
                Open dashboard
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </div>
        </div>
      </header>

      {/* Hero + Live interactive sandbox */}
      <section className="mx-auto max-w-6xl px-6 pt-14 pb-12 md:pt-20 md:pb-16">
        <div className="grid gap-10 lg:grid-cols-12 items-start">
          <div className="lg:col-span-7">
            <div className="mb-4 flex flex-wrap items-center gap-2 text-xs text-[var(--muted-foreground)] animate-fade-up">
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] font-medium">
                Credit Card Fraud Detection · Risk Workbench
              </span>
              {healthQ.data?.model_loaded ? (
                <Badge variant="legit">Live API connected</Badge>
              ) : (
                <Badge variant="outline">FastAPI + Next.js</Badge>
              )}
            </div>

            <h1 className="font-display text-4xl sm:text-5xl md:text-[52px] leading-[1.08] tracking-[-0.02em] text-[var(--foreground)] animate-fade-up stagger-1">
              Fraud detection you can inspect, measure, and explain.
            </h1>

            <p className="mt-5 max-w-xl text-[15px] leading-relaxed text-[var(--muted-foreground)] animate-fade-up stagger-2">
              Five real ML models trained on 284,807 transactions. Try a real held-out record
              in the live console beside this text, flip between AP and ROC-AUC below, or step
              into the full eight-page workbench.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3 animate-fade-up stagger-3">
              <Link href="/dashboard">
                <Button size="lg">
                  Open Risk Dashboard
                  <ArrowRight className="h-4 w-4" />
                </Button>
              </Link>
              <Link href="/laboratory">
                <Button size="lg" variant="outline">
                  Model Laboratory
                </Button>
              </Link>
            </div>
          </div>

          {/* Interactive Live Scoring Console */}
          <div className="lg:col-span-5 animate-fade-up stagger-3">
            <div className="rounded-sm border border-[var(--border-strong)] bg-white p-5 shadow-[0_2px_8px_rgba(20,20,19,0.04)]">
              <div className="flex items-center justify-between border-b border-[var(--border)] pb-3">
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.1em] text-[var(--muted-foreground)]">
                    Live Inference Sandbox
                  </div>
                  <div className="text-xs font-semibold mt-0.5">
                    Try a real held-out transaction
                  </div>
                </div>
                <Badge variant="outline">
                  {healthQ.data?.active_model_name ?? "Waiting"}
                </Badge>
              </div>

              <div className="mt-3.5">
                <SegmentedTabs
                  value={selectedPreset}
                  onChange={handlePresetPick}
                  className="w-full justify-between"
                  options={[
                    { value: "legitimate", label: "Legitimate" },
                    { value: "borderline", label: "Borderline" },
                    { value: "fraud", label: "Fraud" },
                  ]}
                />
              </div>

              <div className="mt-4 min-h-[168px]">
                {sandboxMut.isPending ? (
                  <div className="flex h-40 items-center justify-center text-xs text-[var(--muted-foreground)]">
                    Scoring transaction and computing SHAP drivers...
                  </div>
                ) : liveScore ? (
                  <div className="space-y-4">
                    <div className="flex items-end justify-between">
                      <div>
                        <div className="text-[10px] font-mono uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                          {liveScore.is_unsupervised ? "Anomaly score" : "Fraud probability"}
                        </div>
                        <div className="text-3xl font-semibold tabular-nums mt-0.5">
                          {formatPct(liveScore.score, 2)}
                        </div>
                      </div>
                      <div className="text-right space-y-1">
                        <RiskBadge category={liveScore.risk_category} />
                        <div className="font-mono text-[10px] text-[var(--muted-foreground)]">
                          {formatLatency(liveScore.latency_ms)} ·{" "}
                          {liveScore.is_calibrated ? "calibrated" : "raw"}
                        </div>
                      </div>
                    </div>

                    <RiskGauge score={liveScore.score} threshold={liveScore.threshold_used} />

                    {liveExplain ? (
                      <div className="border-t border-[var(--border)] pt-3">
                        <div className="text-[10px] font-mono uppercase tracking-[0.08em] text-[var(--muted-foreground)] mb-2">
                          Top SHAP contributors (correlation, not causation)
                        </div>
                        <div className="space-y-1.5">
                          {liveExplain.contributions.slice(0, 3).map((c) => {
                            const widthPct = Math.min(100, Math.abs(c.contribution) * 20);
                            return (
                              <div key={c.feature} className="flex items-center gap-2 text-xs tabular-nums">
                                <span className="w-20 font-mono text-[11px] truncate">{c.feature}</span>
                                <div className="flex-1 h-1.5 bg-[var(--surface)] rounded-full overflow-hidden">
                                  <div
                                    style={{ width: `${widthPct}%` }}
                                    className={
                                      c.contribution >= 0
                                        ? "h-full bg-[var(--fraud)] transition-all duration-500"
                                        : "h-full bg-[var(--primary)] transition-all duration-500"
                                    }
                                  />
                                </div>
                                <span
                                  className={
                                    c.contribution >= 0
                                      ? "w-14 text-right font-mono text-[11px] text-[var(--fraud)]"
                                      : "w-14 text-right font-mono text-[11px] text-[var(--primary)]"
                                  }
                                >
                                  {c.contribution >= 0 ? "+" : ""}
                                  {c.contribution.toFixed(2)}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="flex h-40 flex-col items-center justify-center text-center text-xs text-[var(--muted-foreground)] gap-2">
                    <span>Click a preset above to run a live model prediction + SHAP breakdown.</span>
                    <Link href="/detect">
                      <Button size="sm" variant="outline">
                        <Sparkles className="h-3.5 w-3.5" />
                        Open Full Detector
                      </Button>
                    </Link>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Hairline live ledger strip with count-up */}
        <div className="mt-12 grid grid-cols-2 md:grid-cols-4 border-t border-b border-[var(--border)] divide-y md:divide-y-0 md:divide-x divide-[var(--border)] animate-fade-up stagger-4">
          <div className="py-5 pr-6">
            <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
              Dataset transactions
            </div>
            <div className="mt-1.5 text-2xl font-semibold tabular-nums">
              <AnimatedNumber value={summary?.total_rows} />
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--muted-foreground)]">
              {summary?.fraud_count != null
                ? `${formatNumber(summary.fraud_count)} fraud (${summary.fraud_percentage?.toFixed(3)}%)`
                : "30 canonical features"}
            </div>
          </div>
          <div className="py-5 md:px-6">
            <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
              Top Average Precision
            </div>
            <div className="mt-1.5 text-2xl font-semibold tabular-nums text-[var(--primary)]">
              <AnimatedNumber value={bestModel?.evaluation.average_precision} decimals={4} />
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--muted-foreground)]">
              {bestModel ? `${bestModel.model_name} (untouched test)` : "Evaluated on test split"}
            </div>
          </div>
          <div className="py-5 pr-6 md:px-6">
            <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
              Top F1 (OOF-optimal)
            </div>
            <div className="mt-1.5 text-2xl font-semibold tabular-nums">
              <AnimatedNumber value={bestModel?.evaluation.f1} decimals={4} />
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--muted-foreground)]">
              {bestModel ? `ROC-AUC ${bestModel.evaluation.roc_auc.toFixed(4)}` : "Leakage-free threshold"}
            </div>
          </div>
          <div className="py-5 md:pl-6">
            <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
              Production bundle
            </div>
            <div className="mt-1.5 text-2xl font-semibold tabular-nums">
              <AnimatedNumber
                value={bestModel ? bestModel.artifact_size_kb / 1024 : null}
                decimals={2}
                suffix=" MB"
              />
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--muted-foreground)]">
              Single model in RAM · CSV/JSON
            </div>
          </div>
        </div>
      </section>

      {/* Interactive Benchmarks ledger */}
      <section id="benchmarks" className="mx-auto max-w-6xl px-6 py-12 border-t border-[var(--border)]">
        <Reveal>
          <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.12em] font-medium text-[var(--muted-foreground)]">
                Interactive Test-Set Comparison
              </div>
              <h2 className="font-display text-2xl sm:text-3xl tracking-tight mt-1">
                Switch metrics and watch Isolation Forest shift
              </h2>
            </div>
            <SegmentedTabs
              value={benchMetric}
              onChange={setBenchMetric}
              options={[
                { value: "average_precision", label: "AP (Headline)" },
                { value: "pr_auc_trapezoid", label: "PR-AUC Trap." },
                { value: "roc_auc", label: "ROC-AUC" },
                { value: "f1", label: "F1" },
              ]}
            />
          </div>

          <div className="bg-white border border-[var(--border)] rounded-sm divide-y divide-[var(--border)]">
            {allModels.length === 0 ? (
              <div className="py-8 px-4 text-center text-xs text-[var(--muted-foreground)]">
                Connect the FastAPI backend to compare live evaluation metrics.
              </div>
            ) : (
              allModels.map((m) => {
                const val = m.evaluation[benchMetric] ?? 0;
                const isUnsup = m.is_unsupervised;
                return (
                  <div
                    key={m.model_id}
                    className="grid grid-cols-12 items-center gap-4 px-5 py-3.5 hover:bg-[var(--background)]/70 transition-colors"
                  >
                    <div className="col-span-5 sm:col-span-4">
                      <div className="flex items-center gap-2 text-[13px] font-medium">
                        <span>{m.model_name}</span>
                        {m.is_active ? <Badge variant="legit">Active</Badge> : null}
                        {isUnsup ? <Badge variant="warning">Unsupervised</Badge> : null}
                      </div>
                      <div className="text-[11px] text-[var(--muted-foreground)] mt-0.5">
                        {isUnsup ? "Reference only · anomaly score" : m.is_calibrated ? "Platt calibrated" : "Uncalibrated"}
                      </div>
                    </div>
                    <div className="col-span-5 sm:col-span-6">
                      <div className="h-2.5 w-full rounded-[2px] bg-[var(--surface)] overflow-hidden">
                        <div
                          style={{ width: `${Math.max(2, val * 100)}%` }}
                          className={
                            isUnsup
                              ? "h-full bg-[var(--warning)] transition-all duration-500 ease-out"
                              : "h-full bg-[var(--primary)] transition-all duration-500 ease-out"
                          }
                        />
                      </div>
                    </div>
                    <div className="col-span-2 text-right font-mono text-[13px] font-semibold tabular-nums">
                      {val.toFixed(4)}
                    </div>
                  </div>
                );
              })
            )}
          </div>
          <p className="mt-3 text-xs text-[var(--muted-foreground)]">
            Currently sorted by <strong>{metricLabel[benchMetric]}</strong>. Try clicking{" "}
            <strong>ROC-AUC</strong> vs. <strong>AP</strong> to see why ROC-AUC makes weak rare-class
            models look artificially strong.
          </p>
        </Reveal>
      </section>

      {/* Methodology */}
      <section id="methodology" className="mx-auto max-w-6xl px-6 py-14 border-t border-[var(--border)]">
        <Reveal>
          <div className="mb-8">
            <div className="font-mono text-[10px] uppercase tracking-[0.12em] font-medium text-[var(--muted-foreground)]">
              Methodology
            </div>
            <h2 className="font-display text-2xl sm:text-3xl tracking-tight mt-1">
              Built for auditability over visual noise
            </h2>
          </div>

          <div className="grid gap-10 md:grid-cols-3">
            <div className="border-t border-[var(--foreground)] pt-4">
              <div className="font-mono text-xs text-[var(--muted-foreground)]">01</div>
              <h3 className="mt-2 text-base font-semibold tracking-tight">Leakage-free pipeline</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-[var(--muted-foreground)]">
                Duplicate auditing, imputation, scaling, and optional SMOTE happen strictly inside
                training folds. Thresholds are optimized over unique out-of-fold probabilities.
              </p>
            </div>
            <div className="border-t border-[var(--foreground)] pt-4">
              <div className="font-mono text-xs text-[var(--muted-foreground)]">02</div>
              <h3 className="mt-2 text-base font-semibold tracking-tight">Honest uncertainty</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-[var(--muted-foreground)]">
                Platt-calibrated probabilities are separated from raw margins and Isolation Forest
                anomaly scores. Transaction amounts stay unit-neutral proxies, never assumed USD.
              </p>
            </div>
            <div className="border-t border-[var(--foreground)] pt-4">
              <div className="font-mono text-xs text-[var(--muted-foreground)]">03</div>
              <h3 className="mt-2 text-base font-semibold tracking-tight">Inspectable drift & SHAP</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-[var(--muted-foreground)]">
                Every local explanation runs live against the base estimator (SHAP does not prove
                causation). Monitoring uses PSI deciles and an exact two-sample KS-test.
              </p>
            </div>
          </div>
        </Reveal>
      </section>

      {/* Workspace directory */}
      <section id="workspace" className="mx-auto max-w-6xl px-6 py-14 border-t border-[var(--border)]">
        <Reveal>
          <div className="mb-8">
            <div className="font-mono text-[10px] uppercase tracking-[0.12em] font-medium text-[var(--muted-foreground)]">
              Workbench Modules
            </div>
            <h2 className="font-display text-2xl sm:text-3xl tracking-tight mt-1">
              Eight interactive pages, zero placeholders
            </h2>
          </div>

          <div className="grid sm:grid-cols-2 border-t border-[var(--border)]">
            {WORKSPACE_INDEX.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className="group flex items-start justify-between gap-4 border-b border-[var(--border)] py-5 sm:odd:pr-8 sm:even:pl-8 sm:even:border-l hover:bg-[var(--surface)]/60 transition-colors px-2 sm:px-0"
              >
                <div className="flex gap-4">
                  <span className="font-mono text-xs text-[var(--muted-foreground)] pt-0.5">
                    {item.num}
                  </span>
                  <div>
                    <div className="text-sm font-semibold text-[var(--foreground)] group-hover:text-[var(--primary)] transition-colors">
                      {item.name}
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[var(--muted-foreground)] max-w-md">
                      {item.desc}
                    </p>
                  </div>
                </div>
                <ArrowUpRight className="h-4 w-4 shrink-0 text-[var(--muted-foreground)] group-hover:text-[var(--primary)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition-all mt-0.5" />
              </Link>
            ))}
          </div>
        </Reveal>
      </section>

      <footer className="border-t border-[var(--border)] bg-[var(--surface)]/60">
        <div className="mx-auto max-w-6xl px-6 py-8 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 text-xs text-[var(--muted-foreground)]">
          <div className="flex items-center gap-2">
            <span className="font-display text-base text-[var(--foreground)]">FraudLens</span>
            <span>·</span>
            <span>Database-free CSV / JSON / Joblib architecture</span>
          </div>
          <div className="max-w-xl sm:text-right leading-relaxed">
            Time denotes elapsed seconds (not clock time). SHAP attributes feature contributions
            and does not prove causation. Batch exports are temporary on ephemeral hosts.
          </div>
        </div>
      </footer>
    </div>
  );
}
