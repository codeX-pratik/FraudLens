"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  ArrowRight,
  BookOpen,
  FlaskConical,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { api } from "@/lib/api";
import type { LocalExplainResponse, PredictResponse } from "@/lib/types";
import { formatLatency, formatNumber, formatPct } from "@/lib/utils";
import { Badge, Button } from "@/components/ui/primitives";
import {
  AnimatedNumber,
  Reveal,
  RiskBadge,
  RiskGauge,
  SegmentedTabs,
  WelcomeGuideModal,
} from "@/components/shared";

type BenchMetric = "average_precision" | "pr_auc_trapezoid" | "roc_auc" | "f1";

export default function LandingPage() {
  const [guideOpen, setGuideOpen] = React.useState(false);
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
    if (samplesQ.data?.presets?.[key]) sandboxMut.mutate(key);
  };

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

  const allModels = [...supervised, ...unsupervised].sort(
    (a, b) => (b.evaluation[benchMetric] ?? 0) - (a.evaluation[benchMetric] ?? 0)
  );

  return (
    <div className="min-h-screen bg-[var(--background)] text-[var(--foreground)]">
      {/* Minimal top nav */}
      <header className="sticky top-0 z-20 border-b border-[var(--border)] bg-[var(--background)]/85 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-400">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight">FraudLens</span>
          </Link>

          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" onClick={() => setGuideOpen(true)}>
              <BookOpen className="h-3.5 w-3.5 text-emerald-400" />
              Guide
            </Button>
            <Link href="/dashboard">
              <Button size="sm">
                Open App
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </div>
        </div>
      </header>

      {/* Clean hero + live demo card */}
      <section className="mx-auto max-w-6xl px-6 pt-14 pb-12 md:pt-20 md:pb-16">
        <div className="grid gap-10 lg:grid-cols-12 items-center">
          <div className="lg:col-span-6 space-y-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--surface)] px-3 py-1 text-[11px] text-[var(--muted-foreground)] animate-fade-up">
              <span className={`h-1.5 w-1.5 rounded-full ${healthQ.data?.model_loaded ? "bg-emerald-400 animate-live-dot" : "bg-amber-400"}`} />
              {healthQ.data?.model_loaded
                ? `${healthQ.data.active_model_name} loaded · ${summary ? formatNumber(summary.total_rows) : "284,807"} rows`
                : "Explainable Credit Card Fraud Detection"}
            </div>

            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight leading-[1.08] animate-fade-up stagger-1">
              Catch credit card fraud.{" "}
              <span className="text-emerald-400">See why.</span>
            </h1>

            <p className="text-[15px] leading-relaxed text-[var(--muted-foreground)] max-w-md animate-fade-up stagger-2">
              Real ML models trained on 284,807 transactions with live SHAP explanations — no black
              boxes, no fake data.
            </p>

            <div className="flex flex-wrap items-center gap-3 animate-fade-up stagger-3">
              <Link href="/detect">
                <Button size="lg">
                  <ShieldAlert className="h-4 w-4" />
                  Try Fraud Check
                </Button>
              </Link>
              <Button size="lg" variant="outline" onClick={() => setGuideOpen(true)}>
                How it works
              </Button>
            </div>

            {/* Compact 3-stat strip */}
            <div className="grid grid-cols-3 gap-4 pt-4 border-t border-[var(--border)] animate-fade-up stagger-4">
              <div>
                <div className="text-xl font-semibold tabular-nums text-emerald-400">
                  <AnimatedNumber value={bestModel?.evaluation.average_precision} decimals={3} />
                </div>
                <div className="text-[11px] text-[var(--muted-foreground)]">XGBoost AP</div>
              </div>
              <div>
                <div className="text-xl font-semibold tabular-nums">
                  <AnimatedNumber value={summary?.fraud_count} />
                </div>
                <div className="text-[11px] text-[var(--muted-foreground)]">Fraud cases</div>
              </div>
              <div>
                <div className="text-xl font-semibold tabular-nums">
                  0.99 MB
                </div>
                <div className="text-[11px] text-[var(--muted-foreground)]">Model bundle</div>
              </div>
            </div>
          </div>

          {/* Interactive Live Demo Card */}
          <div className="lg:col-span-6 animate-fade-up stagger-2">
            <div className="rounded-xl border border-[var(--border-strong)] bg-[var(--card)] p-5 shadow-2xl">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <div className="text-sm font-semibold">Live Demo</div>
                  <div className="text-[11px] text-[var(--muted-foreground)]">
                    Pick a real held-out transaction
                  </div>
                </div>
                <Badge variant="legit">{healthQ.data?.active_model_name ?? "XGBoost"}</Badge>
              </div>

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

              <div className="mt-5 min-h-[180px]">
                {sandboxMut.isPending ? (
                  <div className="flex h-44 items-center justify-center text-xs text-[var(--muted-foreground)]">
                    Scoring transaction...
                  </div>
                ) : liveScore ? (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-[11px] text-[var(--muted-foreground)]">
                          {liveScore.is_unsupervised ? "Anomaly score" : "Fraud probability"}
                        </div>
                        <div className="text-4xl font-bold tabular-nums mt-0.5">
                          {formatPct(liveScore.score, 1)}
                        </div>
                      </div>
                      <div className="text-right space-y-1.5">
                        <RiskBadge category={liveScore.risk_category} />
                        <div className="font-mono text-[10px] text-[var(--muted-foreground)]">
                          {formatLatency(liveScore.latency_ms)}
                        </div>
                      </div>
                    </div>

                    <RiskGauge score={liveScore.score} threshold={liveScore.threshold_used} />

                    {liveExplain ? (
                      <div className="border-t border-[var(--border)] pt-3 space-y-2">
                        <div className="text-[10px] uppercase tracking-wider text-[var(--muted-foreground)]">
                          Top SHAP drivers
                        </div>
                        {liveExplain.contributions.slice(0, 3).map((c) => {
                          const widthPct = Math.min(100, Math.abs(c.contribution) * 20);
                          return (
                            <div key={c.feature} className="flex items-center gap-3 text-xs tabular-nums">
                              <span className="w-16 font-mono text-[11px] text-[var(--muted-foreground)] truncate">
                                {c.feature}
                              </span>
                              <div className="flex-1 h-2 bg-[var(--surface)] rounded-full overflow-hidden">
                                <div
                                  style={{ width: `${widthPct}%` }}
                                  className={
                                    c.contribution >= 0
                                      ? "h-full rounded-full bg-red-500 transition-all duration-500"
                                      : "h-full rounded-full bg-emerald-500 transition-all duration-500"
                                  }
                                />
                              </div>
                              <span
                                className={`w-12 text-right font-mono text-[11px] ${
                                  c.contribution >= 0 ? "text-red-400" : "text-emerald-400"
                                }`}
                              >
                                {c.contribution >= 0 ? "+" : ""}
                                {c.contribution.toFixed(2)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="flex h-44 items-center justify-center text-xs text-[var(--muted-foreground)]">
                    Select a preset above to run a live prediction.
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Simple 3-card quick actions */}
      <section className="mx-auto max-w-6xl px-6 py-10">
        <Reveal>
          <div className="grid gap-4 md:grid-cols-3">
            <Link
              href="/detect"
              className="group rounded-lg border border-[var(--border)] bg-[var(--card)] p-5 hover:border-emerald-500/40 hover:bg-[var(--card-hover)] transition-all"
            >
              <ShieldAlert className="h-5 w-5 text-emerald-400 mb-3" />
              <div className="text-sm font-semibold group-hover:text-emerald-400 transition-colors">
                Check a Transaction
              </div>
              <p className="mt-1 text-xs text-[var(--muted-foreground)]">
                Load examples and slide V14 to watch fraud risk change live.
              </p>
            </Link>
            <Link
              href="/explain"
              className="group rounded-lg border border-[var(--border)] bg-[var(--card)] p-5 hover:border-emerald-500/40 hover:bg-[var(--card-hover)] transition-all"
            >
              <Sparkles className="h-5 w-5 text-emerald-400 mb-3" />
              <div className="text-sm font-semibold group-hover:text-emerald-400 transition-colors">
                See Why (SHAP)
              </div>
              <p className="mt-1 text-xs text-[var(--muted-foreground)]">
                Click any feature bar to inspect what pushed risk up or down.
              </p>
            </Link>
            <Link
              href="/laboratory"
              className="group rounded-lg border border-[var(--border)] bg-[var(--card)] p-5 hover:border-emerald-500/40 hover:bg-[var(--card-hover)] transition-all"
            >
              <FlaskConical className="h-5 w-5 text-emerald-400 mb-3" />
              <div className="text-sm font-semibold group-hover:text-emerald-400 transition-colors">
                Compare 5 Models
              </div>
              <p className="mt-1 text-xs text-[var(--muted-foreground)]">
                XGBoost, Random Forest, LR, Decision Tree, and Isolation Forest.
              </p>
            </Link>
          </div>
        </Reveal>
      </section>

      {/* Clean interactive model bar comparison */}
      <section className="mx-auto max-w-6xl px-6 py-10 pb-16">
        <Reveal>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--card)] p-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-5">
              <div>
                <h2 className="text-base font-semibold">Model Comparison</h2>
                <p className="text-xs text-[var(--muted-foreground)] mt-0.5">
                  Switch between AP and ROC-AUC to see why accuracy alone misleads on rare fraud.
                </p>
              </div>
              <SegmentedTabs
                value={benchMetric}
                onChange={setBenchMetric}
                options={[
                  { value: "average_precision", label: "AP" },
                  { value: "pr_auc_trapezoid", label: "PR-AUC" },
                  { value: "roc_auc", label: "ROC-AUC" },
                  { value: "f1", label: "F1" },
                ]}
              />
            </div>

            <div className="space-y-3">
              {allModels.length === 0 ? (
                <div className="py-6 text-center text-xs text-[var(--muted-foreground)]">
                  Connect the backend API to load live benchmarks.
                </div>
              ) : (
                allModels.map((m) => {
                  const val = m.evaluation[benchMetric] ?? 0;
                  const isUnsup = m.is_unsupervised;
                  return (
                    <div key={m.model_id} className="grid grid-cols-12 items-center gap-3">
                      <div className="col-span-4 sm:col-span-3 flex items-center gap-2 text-xs font-medium truncate">
                        <span>{m.model_name}</span>
                        {isUnsup ? <Badge variant="warning">Unsup.</Badge> : null}
                      </div>
                      <div className="col-span-6 sm:col-span-7">
                        <div className="h-2.5 w-full rounded-full bg-[var(--surface)] overflow-hidden">
                          <div
                            style={{ width: `${Math.max(2, val * 100)}%` }}
                            className={`h-full rounded-full transition-all duration-500 ease-out ${
                              isUnsup ? "bg-amber-400" : "bg-emerald-500"
                            }`}
                          />
                        </div>
                      </div>
                      <div className="col-span-2 text-right font-mono text-xs font-semibold tabular-nums">
                        {val.toFixed(3)}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </Reveal>
      </section>

      <footer className="border-t border-[var(--border)] py-6 text-center text-[11px] text-[var(--muted-foreground)]">
        FraudLens · Built with FastAPI, XGBoost, SHAP &amp; Next.js · SHAP does not prove causation.
      </footer>

      <WelcomeGuideModal open={guideOpen} onClose={() => setGuideOpen(false)} />
    </div>
  );
}
