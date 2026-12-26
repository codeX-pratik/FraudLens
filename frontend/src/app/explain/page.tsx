"use client";

import * as React from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { Sparkles } from "lucide-react";

import { api, ApiError } from "@/lib/api";
import type { LocalExplainResponse, ShapContribution, TransactionFeatures } from "@/lib/types";
import { formatPct } from "@/lib/utils";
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
} from "@/components/ui/primitives";
import { EmptyState, PageGuide, PageHeader, SegmentedTabs } from "@/components/shared";

export default function ExplainPage() {
  const [tab, setTab] = React.useState<"global" | "local">("global");
  const [dirFilter, setDirFilter] = React.useState<"all" | "up" | "down">("all");
  const [search, setSearch] = React.useState("");
  const [localTx, setLocalTx] = React.useState<TransactionFeatures | null>(null);
  const [localResult, setLocalResult] = React.useState<LocalExplainResponse | null>(null);
  const [selectedDriver, setSelectedDriver] = React.useState<ShapContribution | null>(null);
  const [localErr, setLocalErr] = React.useState<string | null>(null);

  const globalQ = useQuery({ queryKey: ["shap-global"], queryFn: api.explainGlobal });
  const samplesQ = useQuery({ queryKey: ["dataset-samples"], queryFn: api.datasetSamples });

  const explainMut = useMutation({
    mutationFn: api.explainLocal,
    onSuccess: (data) => {
      setLocalErr(null);
      setLocalResult(data);
      setSelectedDriver(data.contributions[0] ?? null);
    },
    onError: (err) => {
      setLocalResult(null);
      setSelectedDriver(null);
      setLocalErr(err instanceof ApiError ? err.message : "Explanation failed.");
    },
  });

  React.useEffect(() => {
    if (typeof window === "undefined") return;
    const id = requestAnimationFrame(() => {
      const params = new URLSearchParams(window.location.search);
      if (params.get("tab") === "local") setTab("local");
      const saved = sessionStorage.getItem("fraudlens_explain_tx");
      if (saved) {
        try {
          const tx = JSON.parse(saved) as TransactionFeatures;
          setLocalTx(tx);
          explainMut.mutate(tx);
        } catch {
          // ignore invalid stored JSON
        }
      }
    });
    return () => cancelAnimationFrame(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const explainPreset = (key: "legitimate" | "borderline" | "fraud") => {
    const preset = samplesQ.data?.presets?.[key];
    if (!preset) return;
    setTab("local");
    setLocalTx(preset.features);
    explainMut.mutate(preset.features);
  };

  const g = globalQ.data;
  const beeswarmData = (g?.beeswarm_points ?? []).map((p) => ({
    ...p,
    yJitter: p.rank + Math.sin(p.shap_value * 123.45 + p.normalized_value * 77.7) * 0.25,
  }));
  const featureRankLabels = Array.from(
    new Map((g?.beeswarm_points ?? []).map((p) => [p.rank, p.feature])).entries()
  ).sort((a, b) => a[0] - b[0]);

  const filteredContribs = (localResult?.contributions ?? [])
    .filter((c) => {
      if (dirFilter === "up" && c.contribution <= 0) return false;
      if (dirFilter === "down" && c.contribution >= 0) return false;
      if (search.trim() && !c.feature.toLowerCase().includes(search.toLowerCase())) return false;
      return true;
    })
    .slice(0, 15);

  return (
    <div>
      <PageHeader
        eyebrow="05 · Feature Attribution"
        title="Explainable AI (SHAP)"
        description="Inspect global importance across 300 held-out cases or click any local SHAP driver to examine its exact contribution."
        actions={
          <SegmentedTabs
            value={tab}
            onChange={setTab}
            options={[
              { value: "global", label: "Global Summary" },
              { value: "local", label: "Local Waterfall" },
            ]}
          />
        }
      />

      <PageGuide pageKey="explain" />

      <Alert variant="warning" className="mb-5">
        <strong>Causation caveat:</strong> SHAP explains how features contributed mathematically to
        the model&apos;s output; <strong>it does not prove causation.</strong>
      </Alert>

      {tab === "global" ? (
        globalQ.isError ? (
          <EmptyState
            title="Global SHAP summary unavailable"
            description={
              globalQ.error instanceof ApiError
                ? globalQ.error.message
                : "Select a supervised model trained with SHAP enabled."
            }
          />
        ) : g ? (
          <div className="space-y-5 animate-fade-up">
            {g.notice ? <Alert variant="neutral">{g.notice}</Alert> : null}

            <div className="grid gap-5 lg:grid-cols-2">
              <Card>
                <CardHeader>
                  <CardTitle>Global Mean |SHAP| Importance ({g.model_name})</CardTitle>
                  <CardDescription>
                    Computed offline on {g.sample_rows} held-out transactions ({g.output_units}).
                  </CardDescription>
                </CardHeader>
                <CardContent className="h-96">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={g.global_importance}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#5f5f57", fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" width={110} tick={{ fill: "#5f5f57", fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 12 }} />
                      <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#114b3c" radius={[0, 2, 2, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle>SHAP Beeswarm (Sampled Distribution)</CardTitle>
                  <CardDescription>
                    Crimson = high feature value, deep pine = low value, right of 0 increases risk.
                  </CardDescription>
                </CardHeader>
                <CardContent className="h-96">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 8, right: 16, left: 24, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" />
                      <XAxis type="number" dataKey="shap_value" name="SHAP value" tick={{ fill: "#5f5f57", fontSize: 10 }} />
                      <YAxis
                        type="number"
                        dataKey="yJitter"
                        domain={[-0.6, Math.max(featureRankLabels.length - 0.4, 1)]}
                        ticks={featureRankLabels.map(([r]) => r)}
                        tickFormatter={(val) => featureRankLabels.find(([r]) => r === val)?.[1] ?? ""}
                        width={96}
                        tick={{ fill: "#5f5f57", fontSize: 11 }}
                      />
                      <ZAxis range={[22, 22]} />
                      <ReferenceLine x={0} stroke="#76766e" strokeDasharray="4 4" />
                      <Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 11 }} />
                      <Scatter data={beeswarmData} name="Sample point">
                        {beeswarmData.map((pt, i) => (
                          <Cell
                            key={i}
                            fill={
                              pt.normalized_value > 0.65
                                ? "#b42318"
                                : pt.normalized_value < 0.35
                                  ? "#114b3c"
                                  : "#9a6700"
                            }
                            fillOpacity={0.78}
                          />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>
          </div>
        ) : null
      ) : (
        <div className="space-y-5 animate-fade-up">
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="outline" disabled={!samplesQ.data?.presets?.legitimate} onClick={() => explainPreset("legitimate")}>
              Explain Legitimate Preset
            </Button>
            <Button size="sm" variant="outline" disabled={!samplesQ.data?.presets?.borderline} onClick={() => explainPreset("borderline")}>
              Explain Borderline Preset
            </Button>
            <Button size="sm" variant="outline" disabled={!samplesQ.data?.presets?.fraud} onClick={() => explainPreset("fraud")}>
              Explain Fraud Preset
            </Button>
          </div>

          {localErr ? <Alert variant="fraud">{localErr}</Alert> : null}

          {!localResult && !explainMut.isPending ? (
            <EmptyState
              title="No transaction selected for local explanation"
              description="Click a held-out preset above or send a transaction from Fraud Detection using 'Explain with SHAP'."
            />
          ) : explainMut.isPending ? (
            <Alert variant="neutral">Computing real SHAP contributions...</Alert>
          ) : localResult ? (
            <>
              {localResult.calibration_note ? <Alert variant="neutral">{localResult.calibration_note}</Alert> : null}
              {localResult.notice ? <Alert variant="warning">{localResult.notice}</Alert> : null}

              <div className="grid gap-4 sm:grid-cols-3">
                <Card className="p-4 border-t-2 border-t-[var(--border-strong)]">
                  <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                    Base Value ({localResult.output_units})
                  </div>
                  <div className="mt-1.5 text-2xl font-semibold tabular-nums">
                    {localResult.base_value.toFixed(4)}
                  </div>
                </Card>
                <Card className="p-4 border-t-2 border-t-[var(--warning)]">
                  <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                    Raw Base Model Output
                  </div>
                  <div className="mt-1.5 text-2xl font-semibold tabular-nums">
                    {localResult.base_model_output.toFixed(4)}
                    {localResult.base_probability != null ? (
                      <span className="ml-2 text-xs font-normal text-[var(--muted-foreground)]">
                        ({formatPct(localResult.base_probability, 2)} raw prob)
                      </span>
                    ) : null}
                  </div>
                </Card>
                <Card className="p-4 border-t-2 border-t-[var(--primary)]">
                  <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                    {localResult.is_calibrated
                      ? "Calibrated Probability (Platt)"
                      : localResult.is_unsupervised
                        ? "Model Mode"
                        : "Model Probability"}
                  </div>
                  <div className="mt-1.5 text-2xl font-semibold tabular-nums text-[var(--primary)]">
                    {localResult.calibrated_probability != null
                      ? formatPct(localResult.calibrated_probability, 2)
                      : localResult.is_unsupervised
                        ? "Anomaly"
                        : localResult.base_probability != null
                          ? formatPct(localResult.base_probability, 2)
                          : "—"}
                  </div>
                </Card>
              </div>

              <div className="grid gap-5 lg:grid-cols-12">
                <Card className="lg:col-span-8">
                  <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                    <div>
                      <CardTitle className="flex items-center gap-2">
                        <Sparkles className="h-4 w-4 text-[var(--primary)]" />
                        Interactive Feature Drivers ({localResult.model_name})
                      </CardTitle>
                      <CardDescription>Click any bar to inspect exact value and attribution delta.</CardDescription>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Input
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                        placeholder="Filter feature..."
                        className="h-8 w-32 text-xs"
                      />
                      <SegmentedTabs
                        value={dirFilter}
                        onChange={setDirFilter}
                        options={[
                          { value: "all", label: "All" },
                          { value: "up", label: "Risk +" },
                          { value: "down", label: "Risk −" },
                        ]}
                      />
                    </div>
                  </CardHeader>
                  <CardContent className="h-96">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={filteredContribs}
                        layout="vertical"
                        margin={{ top: 4, right: 20, left: 24, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" horizontal={false} />
                        <XAxis type="number" tick={{ fill: "#5f5f57", fontSize: 10 }} />
                        <YAxis type="category" dataKey="feature" width={116} tick={{ fill: "#5f5f57", fontSize: 11 }} />
                        <ReferenceLine x={0} stroke="#76766e" />
                        <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 12 }} />
                        <Bar
                          dataKey="contribution"
                          name="SHAP contribution"
                          radius={[2, 2, 2, 2]}
                          style={{ cursor: "pointer" }}
                          onClick={(data) => {
                            if (data?.payload) setSelectedDriver(data.payload as ShapContribution);
                          }}
                        >
                          {filteredContribs.map((entry, idx) => (
                            <Cell
                              key={idx}
                              fill={entry.contribution >= 0 ? "#b42318" : "#114b3c"}
                              fillOpacity={selectedDriver?.feature === entry.feature ? 1 : 0.72}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>

                <Card className="lg:col-span-4">
                  <CardHeader>
                    <CardTitle>Driver Inspector</CardTitle>
                    <CardDescription>Selected feature contribution details.</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    {selectedDriver ? (
                      <>
                        <div>
                          <div className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
                            Feature
                          </div>
                          <div className="font-display text-2xl mt-0.5">{selectedDriver.feature}</div>
                        </div>
                        <div className="divide-y divide-[var(--border)] border border-[var(--border)] rounded-sm text-xs tabular-nums">
                          <div className="flex justify-between px-3 py-2">
                            <span className="text-[var(--muted-foreground)]">Observed value</span>
                            <span className="font-mono">{selectedDriver.feature_value}</span>
                          </div>
                          <div className="flex justify-between px-3 py-2">
                            <span className="text-[var(--muted-foreground)]">SHAP contribution</span>
                            <span
                              className={
                                selectedDriver.contribution >= 0
                                  ? "font-mono font-semibold text-[var(--fraud)]"
                                  : "font-mono font-semibold text-[var(--primary)]"
                              }
                            >
                              {selectedDriver.contribution >= 0 ? "+" : ""}
                              {selectedDriver.contribution.toFixed(5)}
                            </span>
                          </div>
                          <div className="flex justify-between px-3 py-2">
                            <span className="text-[var(--muted-foreground)]">Direction</span>
                            <Badge variant={selectedDriver.contribution >= 0 ? "fraud" : "legit"}>
                              {selectedDriver.contribution >= 0 ? "Increases risk" : "Decreases risk"}
                            </Badge>
                          </div>
                        </div>
                        {localTx ? (
                          <div className="text-[11px] text-[var(--muted-foreground)]">
                            Transaction context: Amount {localTx.Amount.toFixed(2)} · Time{" "}
                            {localTx.Time.toFixed(0)}s
                          </div>
                        ) : null}
                      </>
                    ) : (
                      <div className="text-xs text-[var(--muted-foreground)]">
                        Click any bar in the chart to inspect exact details.
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>
            </>
          ) : null}
        </div>
      )}
    </div>
  );
}
