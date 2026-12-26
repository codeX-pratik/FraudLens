"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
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
import { Activity, ArrowRight, ShieldAlert, ShieldCheck, Wallet } from "lucide-react";

import { api } from "@/lib/api";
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
  Skeleton,
} from "@/components/ui/primitives";
import {
  AnimatedNumber,
  EmptyState,
  KpiCard,
  PageGuide,
  PageHeader,
  RiskBadge,
  SegmentedTabs,
} from "@/components/shared";

export default function DashboardPage() {
  const router = useRouter();
  const [chartView, setChartView] = React.useState<"pr" | "roc" | "f1">("pr");
  const [activityFilter, setActivityFilter] = React.useState<"all" | "flagged" | "legit">("all");

  const summaryQ = useQuery({ queryKey: ["dataset-summary"], queryFn: api.datasetSummary });
  const evalQ = useQuery({ queryKey: ["evaluate"], queryFn: () => api.evaluate() });
  const monQ = useQuery({
    queryKey: ["monitoring"],
    queryFn: api.monitoring,
    refetchInterval: 10_000,
  });
  const settingsQ = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });

  const unit = settingsQ.data?.amount_unit_label || "units";
  const summary = summaryQ.data;
  const mon = monQ.data;
  const supervisedModels = evalQ.data?.selected_group?.supervised_models ?? [];

  const modelChartData = supervisedModels.map((m) => ({
    name: m.model_name,
    ap: Number(m.evaluation.average_precision.toFixed(4)),
    prTrap: Number(m.evaluation.pr_auc_trapezoid.toFixed(4)),
    roc: Number(m.evaluation.roc_auc.toFixed(4)),
    f1: Number(m.evaluation.f1.toFixed(4)),
    recall: Number(m.evaluation.recall.toFixed(4)),
  }));

  const recentPreds = (mon?.recent_predictions ?? []).filter((r) => {
    if (activityFilter === "flagged") return r.prediction === 1;
    if (activityFilter === "legit") return r.prediction === 0;
    return true;
  });

  return (
    <div>
      <PageHeader
        eyebrow="01 · Overview"
        title="Overview Dashboard"
        description="Live metrics computed from the active dataset, trained ML models, and session prediction activity."
        actions={
          <>
            <Link href="/detect">
              <Button size="sm">
                <ShieldAlert className="h-3.5 w-3.5" />
                Analyze Transaction
              </Button>
            </Link>
            <Link href="/laboratory">
              <Button variant="outline" size="sm">
                Model Laboratory
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </>
        }
      />

      <PageGuide pageKey="overview" />

      {summary?.preview_only ? (
        <Alert variant="warning" className="mb-5">
          Showing natural-prevalence preview sample (<strong>{summary.dataset_source}</strong>). Do not
          treat preview counts as full-dataset evaluation metrics.
        </Alert>
      ) : null}

      {summaryQ.isError ? (
        <Alert variant="fraud" className="mb-5">
          Unable to load dataset summary from backend API. Verify the FastAPI server is running.
        </Alert>
      ) : null}

      {summaryQ.isLoading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 mb-5">
          {[1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-24 w-full" />
          ))}
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 mb-5">
          <div className="animate-fade-up stagger-1">
            <Card className="p-4 border-t-2 border-t-[var(--border-strong)]">
              <div className="flex items-center justify-between text-[var(--muted-foreground)]">
                <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">
                  Transactions Analyzed
                </span>
                <Activity className="h-3.5 w-3.5" />
              </div>
              <div className="mt-2 text-2xl font-semibold tabular-nums tracking-tight">
                <AnimatedNumber value={summary?.total_rows} />
              </div>
              <p className="mt-1 text-[11px] text-[var(--muted-foreground)]">
                {summary ? `Source: ${summary.dataset_source}` : "—"}
              </p>
            </Card>
          </div>
          <div className="animate-fade-up stagger-2">
            <Card className="p-4 border-t-2 border-t-[var(--fraud)]">
              <div className="flex items-center justify-between text-[var(--muted-foreground)]">
                <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">
                  Fraudulent (Dataset)
                </span>
                <ShieldAlert className="h-3.5 w-3.5 text-[var(--fraud)]" />
              </div>
              <div className="mt-2 text-2xl font-semibold tabular-nums tracking-tight text-[var(--fraud)]">
                <AnimatedNumber value={summary?.fraud_count} />
              </div>
              <p className="mt-1 text-[11px] text-[var(--muted-foreground)]">
                {summary?.fraud_percentage != null
                  ? `${summary.fraud_percentage.toFixed(4)}% prevalence`
                  : "No target labels"}
              </p>
            </Card>
          </div>
          <div className="animate-fade-up stagger-3">
            <Card className="p-4 border-t-2 border-t-[var(--legit)]">
              <div className="flex items-center justify-between text-[var(--muted-foreground)]">
                <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">
                  Legitimate (Dataset)
                </span>
                <ShieldCheck className="h-3.5 w-3.5 text-[var(--legit)]" />
              </div>
              <div className="mt-2 text-2xl font-semibold tabular-nums tracking-tight text-[var(--legit)]">
                <AnimatedNumber value={summary?.legitimate_count} />
              </div>
              <p className="mt-1 text-[11px] text-[var(--muted-foreground)]">
                {summary ? `${formatNumber(summary.duplicate_rows)} exact duplicates audited` : "—"}
              </p>
            </Card>
          </div>
          <div className="animate-fade-up stagger-4">
            <Card className="p-4 border-t-2 border-t-[var(--border-strong)]">
              <div className="flex items-center justify-between text-[var(--muted-foreground)]">
                <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">
                  Mean Amount ({unit})
                </span>
                <Wallet className="h-3.5 w-3.5" />
              </div>
              <div className="mt-2 text-2xl font-semibold tabular-nums tracking-tight">
                <AnimatedNumber value={summary?.amount_stats.mean} decimals={2} />
              </div>
              <p className="mt-1 text-[11px] text-[var(--muted-foreground)]">
                {summary
                  ? `Median ${formatNumber(summary.amount_stats.median, 2)} · P99 ${formatNumber(summary.amount_stats.p99, 2)}`
                  : "—"}
              </p>
            </Card>
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-3 mb-5">
        <KpiCard
          label="Live Predictions (Session)"
          value={mon ? formatNumber(mon.prediction_totals.total) : "0"}
          sublabel="Resets when server restarts (database-free)"
        />
        <KpiCard
          label="Detected Fraud / Anomalous"
          value={mon ? formatNumber(mon.prediction_totals.fraud_or_anomalous) : "0"}
          sublabel={
            mon && mon.prediction_totals.total > 0
              ? `${mon.prediction_totals.fraud_rate_pct.toFixed(2)}% of predicted`
              : "No predictions yet"
          }
          tone={mon && mon.prediction_totals.fraud_or_anomalous > 0 ? "fraud" : "neutral"}
        />
        <KpiCard
          label="Median Inference Latency"
          value={mon && mon.latency_stats.count > 0 ? formatLatency(mon.latency_stats.p50_ms) : "—"}
          sublabel={
            mon && mon.latency_stats.count > 0
              ? `P95 ${formatLatency(mon.latency_stats.p95_ms)} (${mon.latency_stats.count} single calls)`
              : "Run a single prediction to measure"
          }
        />
      </div>

      <div className="grid gap-5 lg:grid-cols-2 mb-5">
        <Card>
          <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <CardTitle>Supervised Model Performance</CardTitle>
              <CardDescription>Click any bar to inspect full curves in Model Laboratory.</CardDescription>
            </div>
            <SegmentedTabs
              value={chartView}
              onChange={setChartView}
              options={[
                { value: "pr", label: "AP / PR-AUC" },
                { value: "roc", label: "ROC-AUC" },
                { value: "f1", label: "F1 / Recall" },
              ]}
            />
          </CardHeader>
          <CardContent className="h-72">
            {modelChartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-[var(--muted-foreground)]">
                No trained evaluations found yet. Launch training in Model Laboratory.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={modelChartData}
                  margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  onClick={() => router.push("/laboratory")}
                  style={{ cursor: "pointer" }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" vertical={false} />
                  <XAxis dataKey="name" tick={{ fill: "#5f5f57", fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: "#5f5f57", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "#dcdcd6",
                      fontSize: 12,
                      color: "#141413",
                    }}
                  />
                  {chartView === "pr" ? (
                    <>
                      <Bar dataKey="ap" name="Average Precision (AP)" fill="#114b3c" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="prTrap" name="Trapezoidal PR-AUC" fill="#9a6700" radius={[2, 2, 0, 0]} />
                    </>
                  ) : chartView === "roc" ? (
                    <Bar dataKey="roc" name="ROC-AUC" fill="#475467" radius={[2, 2, 0, 0]} />
                  ) : (
                    <>
                      <Bar dataKey="f1" name="F1 Score" fill="#114b3c" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="recall" name="Recall" fill="#b42318" radius={[2, 2, 0, 0]} />
                    </>
                  )}
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Fraud Incidence Across Elapsed Time</CardTitle>
            <CardDescription>
              Elapsed seconds from first transaction (not clock time / hour of day).
            </CardDescription>
          </CardHeader>
          <CardContent className="h-72">
            {!summary || summary.time_distribution.length === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-[var(--muted-foreground)]">
                Dataset distribution unavailable.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={summary.time_distribution}
                  margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: "#5f5f57", fontSize: 10 }}
                    interval={3}
                  />
                  <YAxis tick={{ fill: "#5f5f57", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "#dcdcd6",
                      fontSize: 12,
                      color: "#141413",
                    }}
                  />
                  <Bar dataKey="fraud_count" name="Fraud count" radius={[2, 2, 0, 0]}>
                    {summary.time_distribution.map((entry, idx) => (
                      <Cell key={idx} fill={entry.fraud_count > 25 ? "#b42318" : "#9a6700"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <CardTitle>Recent Prediction Activity</CardTitle>
            <CardDescription>
              In-memory session ring buffer (latest 50 single-transaction calls).
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <SegmentedTabs
              value={activityFilter}
              onChange={setActivityFilter}
              options={[
                { value: "all", label: "All", count: mon?.recent_predictions.length ?? 0 },
                { value: "flagged", label: "Flagged" },
                { value: "legit", label: "Legit" },
              ]}
            />
            <Badge variant="outline">Ephemeral</Badge>
          </div>
        </CardHeader>
        <CardContent>
          {recentPreds.length === 0 ? (
            <EmptyState
              title="No matching predictions in this session"
              description="Submit a single transaction on Fraud Detection to populate live activity and latency metrics."
              action={
                <Link href="/detect">
                  <Button size="sm" variant="outline">
                    Go to Fraud Detection
                  </Button>
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--border)] text-[10px] uppercase tracking-[0.06em] text-[var(--muted-foreground)]">
                  <tr>
                    <th className="py-2 pr-4 font-medium">ID</th>
                    <th className="py-2 pr-4 font-medium text-right">Amount ({unit})</th>
                    <th className="py-2 pr-4 font-medium text-right">Score</th>
                    <th className="py-2 pr-4 font-medium">Type</th>
                    <th className="py-2 pr-4 font-medium">Risk Tier</th>
                    <th className="py-2 pr-4 font-medium text-right">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)] tabular-nums">
                  {recentPreds.slice(0, 12).map((row) => (
                    <tr key={row.prediction_id} className="hover:bg-[var(--background)]/70 transition-colors">
                      <td className="py-2.5 pr-4 font-mono text-[11px]">{row.prediction_id}</td>
                      <td className="py-2.5 pr-4 text-right">{formatNumber(row.amount, 2)}</td>
                      <td className="py-2.5 pr-4 text-right font-medium">{formatPct(row.score, 2)}</td>
                      <td className="py-2.5 pr-4 text-[var(--muted-foreground)]">{row.score_type}</td>
                      <td className="py-2.5 pr-4">
                        <RiskBadge category={row.risk_category} />
                      </td>
                      <td className="py-2.5 pr-4 text-right">{formatLatency(row.latency_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
