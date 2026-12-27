"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { z } from "zod";
import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronUp, ShieldAlert, Sparkles } from "lucide-react";

import { api, ApiError } from "@/lib/api";
import { FEATURE_COLUMNS, type PredictResponse, type TransactionFeatures } from "@/lib/types";
import { formatLatency, formatPct } from "@/lib/utils";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Input,
  Label,
} from "@/components/ui/primitives";
import { PageGuide, PageHeader, RiskBadge, RiskGauge } from "@/components/shared";

const schemaShape = Object.fromEntries(
  FEATURE_COLUMNS.map((col) => [
    col,
    col === "Amount"
      ? z.coerce.number().min(0, "Amount must be >= 0")
      : z.coerce.number().finite("Must be a valid number"),
  ])
) as Record<(typeof FEATURE_COLUMNS)[number], z.ZodNumber>;

const formSchema = z.object(schemaShape);
const V_FEATURES = FEATURE_COLUMNS.filter((c) => c.startsWith("V"));
const QUICK_SLIDERS: Array<{ key: "V14" | "V12" | "V10" | "V4"; label: string; min: number; max: number }> = [
  { key: "V14", label: "V14 (top fraud signal)", min: -20, max: 5 },
  { key: "V12", label: "V12", min: -18, max: 5 },
  { key: "V10", label: "V10", min: -18, max: 5 },
  { key: "V4", label: "V4", min: -5, max: 12 },
];

const DEFAULT_VALUES: TransactionFeatures = Object.fromEntries(
  FEATURE_COLUMNS.map((c) => [c, 0])
) as TransactionFeatures;

export default function DetectPage() {
  const router = useRouter();
  const qc = useQueryClient();
  const [showVFeatures, setShowVFeatures] = React.useState(false);
  const [result, setResult] = React.useState<PredictResponse | null>(null);
  const [apiError, setApiError] = React.useState<string | null>(null);
  const [presetMeta, setPresetMeta] = React.useState<string | null>(null);

  const samplesQ = useQuery({ queryKey: ["dataset-samples"], queryFn: api.datasetSamples });
  const settingsQ = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const unit = settingsQ.data?.amount_unit_label || "units";

  const form = useForm<TransactionFeatures>({
    resolver: zodResolver(formSchema) as never,
    defaultValues: DEFAULT_VALUES,
  });

  const watchedV = form.watch(["V14", "V12", "V10", "V4"]);

  const predictMut = useMutation({
    mutationFn: api.predictSingle,
    onSuccess: (data) => {
      setApiError(null);
      setResult(data);
      qc.invalidateQueries({ queryKey: ["monitoring"] });
    },
    onError: (err) => {
      setResult(null);
      setApiError(err instanceof ApiError ? err.message : "Prediction failed.");
    },
  });

  const loadPreset = (key: "legitimate" | "borderline" | "fraud") => {
    const preset = samplesQ.data?.presets?.[key];
    if (!preset) return;
    form.reset(preset.features);
    setPresetMeta(
      `Loaded held-out ${preset.label} (actual Class=${preset.actual_class}, ref score=${formatPct(preset.model_score, 2)})`
    );
    predictMut.mutate(preset.features);
  };

  const onSubmit = (values: TransactionFeatures) => {
    predictMut.mutate(values);
  };

  const handleExplain = () => {
    const values = form.getValues();
    if (typeof window !== "undefined") {
      sessionStorage.setItem("fraudlens_explain_tx", JSON.stringify(values));
    }
    router.push("/explain?tab=local");
  };

  return (
    <div>
      <PageHeader
        eyebrow="03 · Single Scoring"
        title="Fraud Detection"
        description="Load a real held-out transaction, tweak top PCA signals interactively, and watch the live fraud probability gauge move."
        actions={
          <div className="flex flex-wrap gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!samplesQ.data?.presets?.legitimate}
              onClick={() => loadPreset("legitimate")}
            >
              Load Legitimate
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!samplesQ.data?.presets?.borderline}
              onClick={() => loadPreset("borderline")}
            >
              Load Borderline
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!samplesQ.data?.presets?.fraud}
              onClick={() => loadPreset("fraud")}
            >
              Load Fraud
            </Button>
          </div>
        }
      />

      <PageGuide pageKey="detect" />

      {presetMeta ? <Alert variant="neutral" className="mb-4">{presetMeta}</Alert> : null}
      {apiError ? <Alert variant="fraud" className="mb-4">{apiError}</Alert> : null}

      <div className="grid gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle>Interactive Feature Workbench</CardTitle>
            <CardDescription>
              Drag key signal sliders to run what-if sensitivity checks, or expand all 28 PCA features.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-5">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <Label htmlFor="Time">Time (elapsed seconds)</Label>
                  <Input id="Time" type="number" step="any" {...form.register("Time")} />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="Amount">Amount ({unit})</Label>
                  <Input id="Amount" type="number" step="any" {...form.register("Amount")} />
                </div>
              </div>

              {/* What-if sensitivity sliders */}
              <div className="rounded-sm border border-[var(--border)] bg-[var(--background)] p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                    What-If Sensitivity Sliders (Top Signals)
                  </span>
                  <span className="text-[10px] text-[var(--muted-foreground)]">
                    Release slider → Run Fraud Check
                  </span>
                </div>
                <div className="grid gap-3 sm:grid-cols-2">
                  {QUICK_SLIDERS.map((s, idx) => {
                    const currentVal = Number(watchedV[idx] ?? 0);
                    return (
                      <div key={s.key} className="space-y-1">
                        <div className="flex justify-between text-xs tabular-nums">
                          <span className="font-medium">{s.label}</span>
                          <span className="font-mono text-[11px] text-[var(--muted-foreground)]">
                            {currentVal.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={0.1}
                          value={Math.max(s.min, Math.min(s.max, currentVal))}
                          onChange={(e) =>
                            form.setValue(s.key, Number(e.target.value), { shouldDirty: true })
                          }
                          className="w-full accent-emerald-500 cursor-pointer"
                        />
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="rounded-sm border border-[var(--border)] bg-[var(--surface)]/60">
                <button
                  type="button"
                  onClick={() => setShowVFeatures((v) => !v)}
                  className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-medium cursor-pointer hover:bg-[var(--muted)]/50"
                >
                  <span>All PCA Components (V1–V28)</span>
                  {showVFeatures ? (
                    <ChevronUp className="h-4 w-4 text-[var(--muted-foreground)]" />
                  ) : (
                    <ChevronDown className="h-4 w-4 text-[var(--muted-foreground)]" />
                  )}
                </button>
                {showVFeatures ? (
                  <div className="grid gap-3 border-t border-[var(--border)] bg-[var(--card)] p-4 sm:grid-cols-4 animate-guide-expand">
                    {V_FEATURES.map((col) => (
                      <div key={col} className="space-y-1">
                        <Label htmlFor={col} className="text-[11px] text-[var(--muted-foreground)]">
                          {col}
                        </Label>
                        <Input
                          id={col}
                          type="number"
                          step="any"
                          className="h-8 text-xs tabular-nums"
                          {...form.register(col)}
                        />
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>

              <div className="flex flex-wrap gap-3">
                <Button type="submit" disabled={predictMut.isPending}>
                  <ShieldAlert className="h-4 w-4" />
                  {predictMut.isPending ? "Scoring..." : "Run Fraud Check"}
                </Button>
                <Button type="button" variant="outline" onClick={handleExplain}>
                  <Sparkles className="h-4 w-4" />
                  Explain with SHAP
                </Button>
              </div>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle>Prediction Assessment</CardTitle>
            <CardDescription>Real-time score, risk band gauge, and model metadata.</CardDescription>
          </CardHeader>
          <CardContent>
            {!result ? (
              <div className="flex h-64 flex-col items-center justify-center text-center text-xs text-[var(--muted-foreground)]">
                Load a held-out preset above or tweak sliders and click <strong>Run Fraud Check</strong>.
              </div>
            ) : (
              <div className="space-y-5 animate-fade-up">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                      {result.is_unsupervised ? "Normalized Anomaly Score" : "Fraud Probability"}
                    </div>
                    <div className="mt-1 text-4xl font-semibold tabular-nums">
                      {formatPct(result.score, 2)}
                    </div>
                  </div>
                  <RiskBadge category={result.risk_category} />
                </div>

                <RiskGauge
                  score={result.score}
                  threshold={result.threshold_used}
                  lowMax={settingsQ.data?.risk_low_max ?? 0.2}
                  mediumMax={settingsQ.data?.risk_medium_max ?? 0.5}
                  highMax={settingsQ.data?.risk_high_max ?? 0.8}
                />

                <div className="flex flex-wrap gap-2">
                  <Badge variant={result.prediction === 1 ? "fraud" : "legit"}>
                    {result.prediction_label.toUpperCase()} ({result.prediction})
                  </Badge>
                  <Badge variant={result.is_calibrated ? "legit" : "warning"}>
                    {result.is_unsupervised
                      ? "Anomaly Score"
                      : result.is_calibrated
                        ? "Calibrated"
                        : "Uncalibrated"}
                  </Badge>
                  {result.manual_threshold_override_active ? (
                    <Badge variant="warning">Manual override active</Badge>
                  ) : null}
                </div>

                <div className="divide-y divide-[var(--border)] rounded-sm border border-[var(--border)] text-xs">
                  <div className="flex justify-between px-3 py-2">
                    <span className="text-[var(--muted-foreground)]">Active Model</span>
                    <span className="font-medium">{result.model_name}</span>
                  </div>
                  <div className="flex justify-between px-3 py-2">
                    <span className="text-[var(--muted-foreground)]">Decision Threshold</span>
                    <span className="tabular-nums">
                      {result.threshold_used.toFixed(4)} ({result.threshold_mode})
                    </span>
                  </div>
                  <div className="flex justify-between px-3 py-2">
                    <span className="text-[var(--muted-foreground)]">Inference Latency</span>
                    <span className="tabular-nums">{formatLatency(result.latency_ms)}</span>
                  </div>
                  <div className="flex justify-between px-3 py-2">
                    <span className="text-[var(--muted-foreground)]">Prediction ID</span>
                    <span className="font-mono text-[11px]">{result.prediction_id}</span>
                  </div>
                </div>

                <Button variant="outline" className="w-full" onClick={handleExplain}>
                  <Sparkles className="h-4 w-4" />
                  Inspect SHAP Waterfall Explanation
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
