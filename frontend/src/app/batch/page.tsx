"use client";

import * as React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowUpDown, Download, UploadCloud } from "lucide-react";

import { api, ApiError } from "@/lib/api";
import type { BatchPredictResponse } from "@/lib/types";
import { formatLatency, formatNumber, formatPct } from "@/lib/utils";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/primitives";
import { EmptyState, KpiCard, PageGuide, PageHeader, RiskBadge, RiskGauge, SegmentedTabs } from "@/components/shared";
import { DARK_TOOLTIP_PROPS } from "@/components/shared/chart-theme";

export default function BatchPredictionPage() {
  const qc = useQueryClient();
  const fileRef = React.useRef<HTMLInputElement>(null);
  const [result, setResult] = React.useState<BatchPredictResponse | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [rowFilter, setRowFilter] = React.useState<"all" | "flagged" | "legit">("all");
  const [sortDesc, setSortDesc] = React.useState(true);
  const [selectedRow, setSelectedRow] = React.useState<Record<string, string | number> | null>(null);

  const settingsQ = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const unit = settingsQ.data?.amount_unit_label || "units";

  const batchMut = useMutation({
    mutationFn: api.predictBatch,
    onSuccess: (data) => {
      setError(null);
      setResult(data);
      setSelectedRow(data.preview_rows[0] ?? null);
      qc.invalidateQueries({ queryKey: ["monitoring"] });
    },
    onError: (err) => {
      setResult(null);
      setSelectedRow(null);
      setError(err instanceof ApiError ? err.message : "Batch prediction failed.");
    },
  });

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setError(null);
    batchMut.mutate(f);
    e.target.value = "";
  };

  const riskChartData = result
    ? Object.entries(result.risk_distribution).map(([category, count]) => ({ category, count }))
    : [];

  const scoreCol = result?.is_unsupervised ? "anomaly_score" : "fraud_probability";

  const filteredRows = (result?.preview_rows ?? [])
    .filter((r) => {
      if (rowFilter === "flagged") return Number(r.prediction) === 1;
      if (rowFilter === "legit") return Number(r.prediction) === 0;
      return true;
    })
    .slice()
    .sort((a, b) => {
      const av = Number(a[scoreCol] ?? 0);
      const bv = Number(b[scoreCol] ?? 0);
      return sortDesc ? bv - av : av - bv;
    });

  return (
    <div>
      <PageHeader
        eyebrow="04 · Bulk Scoring"
        title="Batch Prediction"
        description="Upload a CSV with the canonical 30 features (max 10 MB on cloud demo) to score in bulk, filter flagged rows, inspect drift, and download results. Don't have a file? Click Sample CSV."
        actions={
          <>
            <a href={api.sampleBatchCsvUrl()} download="fraudlens_sample_batch_60rows.csv">
              <Button variant="outline" size="sm">
                <Download className="h-3.5 w-3.5" />
                Sample CSV (60 rows)
              </Button>
            </a>
            <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={handleFile} />
            <Button onClick={() => fileRef.current?.click()} disabled={batchMut.isPending} size="sm">
              <UploadCloud className="h-3.5 w-3.5" />
              {batchMut.isPending ? "Scoring CSV..." : "Upload CSV for Batch Scoring"}
            </Button>
            {result ? (
              <a href={api.batchDownloadUrl(result.download_url)} download>
                <Button variant="outline" size="sm">
                  <Download className="h-3.5 w-3.5" />
                  Download Predictions CSV
                </Button>
              </a>
            ) : null}
          </>
        }
      />

      <PageGuide pageKey="batch" />

      {error ? <Alert variant="fraud" className="mb-4">{error}</Alert> : null}

      {!result ? (
        <EmptyState
          title="No batch file scored yet"
          description="Upload any CSV containing Time, V1–V28, and Amount (Class is optional; max 10 MB on the cloud demo). Don't have a CSV? Download the 60-row sample CSV first and upload it here. Exports are temporary and should be downloaded immediately."
          action={
            <div className="flex flex-wrap justify-center gap-2">
              <a href={api.sampleBatchCsvUrl()} download="fraudlens_sample_batch_60rows.csv">
                <Button variant="outline" size="sm">
                  <Download className="h-3.5 w-3.5" />
                  Download Sample CSV
                </Button>
              </a>
              <Button onClick={() => fileRef.current?.click()} size="sm">
                <UploadCloud className="h-3.5 w-3.5" />
                Select CSV File
              </Button>
            </div>
          }
        />
      ) : (
        <div className="space-y-5 animate-fade-up">
          <Alert variant="warning">{result.ephemeral_notice}</Alert>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Total Processed"
              value={formatNumber(result.total_processed)}
              sublabel={`${result.model_name} · ${formatLatency(result.latency_ms)}`}
            />
            <KpiCard
              label={result.is_unsupervised ? "Predicted Anomalous" : "Predicted Fraud"}
              value={formatNumber(result.predicted_fraud)}
              sublabel={`${result.fraud_rate_pct.toFixed(2)}% flagged (thr ${result.threshold_used.toFixed(4)})`}
              tone="fraud"
            />
            <KpiCard
              label={result.is_unsupervised ? "Predicted Normal" : "Predicted Legitimate"}
              value={formatNumber(result.predicted_legitimate)}
              tone="legit"
            />
            <KpiCard
              label="Batch Drift Snapshot"
              value={
                result.drift_snapshot.status === "ok"
                  ? result.drift_snapshot.overall_severity.toUpperCase()
                  : result.drift_snapshot.status.toUpperCase()
              }
              sublabel={`Based on ${result.drift_snapshot.sample_count} rows`}
              tone={
                result.drift_snapshot.overall_severity === "significant"
                  ? "fraud"
                  : result.drift_snapshot.overall_severity === "moderate"
                    ? "warning"
                    : "legit"
              }
            />
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="lg:col-span-5 space-y-5">
              <Card>
                <CardHeader>
                  <CardTitle>Risk Distribution</CardTitle>
                  <CardDescription>Count of transactions by risk tier in this batch.</CardDescription>
                </CardHeader>
                <CardContent className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={riskChartData} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#262d38" vertical={false} />
                      <XAxis dataKey="category" tick={{ fill: "#94a0b2", fontSize: 11 }} />
                      <YAxis tick={{ fill: "#94a0b2", fontSize: 11 }} />
                      <Tooltip {...DARK_TOOLTIP_PROPS} />
                      <Bar dataKey="count" name="Transactions" radius={[3, 3, 0, 0]}>
                        {riskChartData.map((entry, idx) => (
                          <Cell
                            key={idx}
                            fill={
                              entry.category === "CRITICAL" || entry.category === "SEVERE"
                                ? "#ef4444"
                                : entry.category === "LOW" || entry.category === "NORMAL"
                                  ? "#10b981"
                                  : "#f59e0b"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {selectedRow ? (
                <Card>
                  <CardHeader>
                    <CardTitle>Selected Row Inspector (#{selectedRow.row_index})</CardTitle>
                    <CardDescription>Click any row in the preview table to inspect its score position.</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    <div className="flex items-center justify-between text-xs tabular-nums">
                      <span>Amount: <strong>{formatNumber(Number(selectedRow.Amount), 2)} {unit}</strong></span>
                      <RiskBadge category={String(selectedRow.risk_category)} />
                    </div>
                    <RiskGauge
                      score={Number(selectedRow[scoreCol] ?? 0)}
                      threshold={result.threshold_used}
                    />
                  </CardContent>
                </Card>
              ) : null}
            </div>

            <Card className="lg:col-span-7">
              <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div>
                  <CardTitle>Interactive Prediction Preview</CardTitle>
                  <CardDescription>
                    {result.preview_truncated
                      ? "First 100 rows shown. Download CSV for full predictions."
                      : `All ${result.preview_rows.length} rows shown.`}
                  </CardDescription>
                </div>
                <div className="flex items-center gap-2">
                  <SegmentedTabs
                    value={rowFilter}
                    onChange={setRowFilter}
                    options={[
                      { value: "all", label: "All" },
                      { value: "flagged", label: "Flagged" },
                      { value: "legit", label: "Legit" },
                    ]}
                  />
                  <Badge variant="outline">{result.filename}</Badge>
                </div>
              </CardHeader>
              <CardContent className="max-h-96 overflow-auto">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="sticky top-0 bg-[var(--card)] border-b border-[var(--border)] text-[10px] uppercase tracking-[0.06em] text-[var(--muted-foreground)]">
                    <tr>
                      <th className="py-2 pr-3 font-medium">#</th>
                      <th className="py-2 pr-3 font-medium text-right">Amount ({unit})</th>
                      <th className="py-2 pr-3 font-medium text-right">
                        <button
                          type="button"
                          onClick={() => setSortDesc((d) => !d)}
                          className="inline-flex items-center gap-1 hover:text-[var(--foreground)] cursor-pointer"
                        >
                          {result.is_unsupervised ? "Score" : "Fraud Prob."}
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="py-2 pr-3 font-medium">Label</th>
                      <th className="py-2 pr-3 font-medium">Risk Tier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredRows.map((row) => {
                      const score = Number(row[scoreCol]);
                      const isSel = selectedRow?.row_index === row.row_index;
                      return (
                        <tr
                          key={String(row.row_index)}
                          onClick={() => setSelectedRow(row)}
                          className={
                            isSel
                              ? "bg-[var(--surface)] cursor-pointer"
                              : "hover:bg-[var(--background)] cursor-pointer transition-colors"
                          }
                        >
                          <td className="py-2 pr-3 text-[var(--muted-foreground)]">{row.row_index}</td>
                          <td className="py-2 pr-3 text-right">{formatNumber(Number(row.Amount), 2)}</td>
                          <td className="py-2 pr-3 text-right font-medium">{formatPct(score, 2)}</td>
                          <td className="py-2 pr-3">
                            <RiskBadge category={String(row.prediction_label)} />
                          </td>
                          <td className="py-2 pr-3">
                            <RiskBadge category={String(row.risk_category)} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
