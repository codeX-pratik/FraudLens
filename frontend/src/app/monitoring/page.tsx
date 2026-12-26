"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "@/lib/api";
import { formatLatency, formatNumber } from "@/lib/utils";
import {
  Alert,
  Badge,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/primitives";
import { KpiCard, PageGuide, PageHeader, RiskBadge, SegmentedTabs } from "@/components/shared";

export default function MonitoringPage() {
  const [sevFilter, setSevFilter] = React.useState<"all" | "significant" | "moderate" | "stable">("all");
  const [selectedFeat, setSelectedFeat] = React.useState<string | null>(null);

  const monQ = useQuery({
    queryKey: ["monitoring"],
    queryFn: api.monitoring,
    refetchInterval: 8_000,
  });

  const m = monQ.data;
  const activeDrift = m?.latest_batch_drift ?? m?.rolling_drift;
  const filteredDrift = (activeDrift?.features ?? []).filter(
    (f) => sevFilter === "all" || f.severity === sevFilter
  );
  const topDriftFeature =
    activeDrift?.features?.find((f) => f.feature === selectedFeat) ??
    activeDrift?.features?.[0] ??
    null;

  return (
    <div>
      <PageHeader
        eyebrow="07 · Serving Telemetry"
        title="Model Monitoring"
        description="Active model metadata, inference latency, prediction distributions, and PSI / exact two-sample KS-test feature drift."
      />

      <PageGuide pageKey="monitoring" />

      {m?.monitoring_note ? (
        <Alert variant="warning" className="mb-4">
          <strong>Ground-truth limitation:</strong> {m.monitoring_note}
        </Alert>
      ) : null}

      {m?.ephemeral_note ? (
        <Alert variant="neutral" className="mb-6">
          {m.ephemeral_note}
        </Alert>
      ) : null}

      {m ? (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Active Model"
              value={m.active_model?.model_name ?? "None"}
              sublabel={
                m.active_model
                  ? `${m.active_model.artifact_size_kb.toFixed(0)} KB · ${m.active_model.split_strategy}`
                  : "Load a model in Settings"
              }
            />
            <KpiCard
              label="Latency (P50 / P95)"
              value={m.latency_stats.count > 0 ? formatLatency(m.latency_stats.p50_ms) : "—"}
              sublabel={
                m.latency_stats.count > 0
                  ? `P95: ${formatLatency(m.latency_stats.p95_ms)} (${m.latency_stats.count} calls)`
                  : "No single predictions yet"
              }
            />
            <KpiCard
              label="Predictions (Session)"
              value={formatNumber(m.prediction_totals.total)}
              sublabel={`${m.prediction_totals.fraud_rate_pct.toFixed(2)}% flagged`}
            />
            <KpiCard
              label="Latest Drift Status"
              value={
                activeDrift?.status === "ok"
                  ? activeDrift.overall_severity.toUpperCase()
                  : "INSUFFICIENT DATA"
              }
              sublabel={
                activeDrift
                  ? `${activeDrift.sample_count} samples${activeDrift.source_file ? ` (${activeDrift.source_file})` : ""}`
                  : "No samples yet"
              }
              tone={
                activeDrift?.overall_severity === "significant"
                  ? "fraud"
                  : activeDrift?.overall_severity === "moderate"
                    ? "warning"
                    : "neutral"
              }
            />
          </div>

          {/* Drift table & histogram comparison */}
          <div className="grid gap-6 lg:grid-cols-12">
            <Card className="lg:col-span-7">
              <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div>
                  <CardTitle>Feature Drift Indicators (Click Row to Plot)</CardTitle>
                  <CardDescription>
                    {m.latest_batch_drift
                      ? `Latest batch snapshot: ${m.latest_batch_drift.source_file}`
                      : "Rolling single-prediction buffer"}
                  </CardDescription>
                </div>
                <div className="flex items-center gap-2">
                  <SegmentedTabs
                    value={sevFilter}
                    onChange={setSevFilter}
                    options={[
                      { value: "all", label: "All" },
                      { value: "significant", label: "Significant" },
                      { value: "moderate", label: "Moderate" },
                      { value: "stable", label: "Stable" },
                    ]}
                  />
                  <Badge variant="outline">
                    GT: {m.ground_truth_available ? "Yes" : "No"}
                  </Badge>
                </div>
              </CardHeader>
              <CardContent>
                {activeDrift?.status !== "ok" ? (
                  <Alert variant="neutral">{activeDrift?.note || "Run a batch CSV upload (25+ rows) to inspect PSI and KS-test drift."}</Alert>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs tabular-nums">
                      <thead className="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                        <tr>
                          <th className="py-2 pr-3 font-medium">Feature</th>
                          <th className="py-2 pr-3 font-medium">PSI</th>
                          <th className="py-2 pr-3 font-medium">KS Stat</th>
                          <th className="py-2 pr-3 font-medium">KS p-value</th>
                          <th className="py-2 pr-3 font-medium">Mean Shift (z)</th>
                          <th className="py-2 pr-3 font-medium">Severity</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border)]">
                        {filteredDrift.map((f) => (
                          <tr
                            key={f.feature}
                            onClick={() => setSelectedFeat(f.feature)}
                            className={
                              topDriftFeature?.feature === f.feature
                                ? "bg-[var(--surface)] cursor-pointer"
                                : "hover:bg-[var(--background)] cursor-pointer transition-colors"
                            }
                          >
                            <td className="py-2 pr-3 font-medium">{f.feature}</td>
                            <td className="py-2 pr-3">{f.psi.toFixed(4)}</td>
                            <td className="py-2 pr-3">{f.ks_stat?.toFixed(4) ?? "—"}</td>
                            <td className="py-2 pr-3">{f.ks_pvalue?.toFixed(4) ?? "—"}</td>
                            <td className="py-2 pr-3">{f.mean_shift_z.toFixed(2)}</td>
                            <td className="py-2 pr-3">
                              <RiskBadge category={f.severity} />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="lg:col-span-5">
              <CardHeader>
                <CardTitle>
                  Distribution Shift: {topDriftFeature ? topDriftFeature.feature : "Waiting for data"}
                </CardTitle>
                <CardDescription>Training reference deciles (%) vs. incoming batch (%).</CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                {!topDriftFeature ? (
                  <div className="flex h-full items-center justify-center text-xs text-[var(--muted-foreground)]">
                    Run a batch prediction (25+ rows) to visualize reference vs. incoming bins.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={topDriftFeature.bins} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                      <XAxis dataKey="label" tick={{ fill: "var(--muted-foreground)", fontSize: 10 }} />
                      <YAxis tick={{ fill: "var(--muted-foreground)", fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--card)",
                          borderColor: "var(--border)",
                          fontSize: 11,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="reference_pct" name="Reference %" fill="#64748b" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="incoming_pct" name="Incoming %" fill="#9a6700" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </CardContent>
            </Card>
          </div>

          {m.active_model ? (
            <Card>
              <CardHeader>
                <CardTitle>Active Model Metadata</CardTitle>
              </CardHeader>
              <CardContent className="grid gap-3 sm:grid-cols-4 text-xs">
                <div>
                  <span className="text-[var(--muted-foreground)] block">Model ID</span>
                  <span className="font-mono text-[11px]">{m.active_model.model_id}</span>
                </div>
                <div>
                  <span className="text-[var(--muted-foreground)] block">Duplicate Mode</span>
                  <span>{m.active_model.duplicate_mode}</span>
                </div>
                <div>
                  <span className="text-[var(--muted-foreground)] block">Imbalance Strategy</span>
                  <span>{m.active_model.imbalance_strategy}</span>
                </div>
                <div>
                  <span className="text-[var(--muted-foreground)] block">Threshold</span>
                  <span className="tabular-nums">
                    {m.active_model.threshold_used.toFixed(4)} ({m.active_model.threshold_mode})
                  </span>
                </div>
              </CardContent>
            </Card>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
