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
import { ArrowUpDown, UploadCloud } from "lucide-react";

import { api, ApiError } from "@/lib/api";
import { formatAmount, formatNumber } from "@/lib/utils";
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
import { KpiCard, PageGuide, PageHeader, SegmentedTabs } from "@/components/shared";

const PREVIEW_COLS = ["Time", "Amount", "V1", "V2", "V3", "V4", "V10", "V12", "V14", "V17", "Class"];

export default function DatasetExplorerPage() {
  const qc = useQueryClient();
  const fileRef = React.useRef<HTMLInputElement>(null);
  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = React.useState<string | null>(null);
  const [corrFilter, setCorrFilter] = React.useState<"all" | "positive" | "negative">("all");
  const [classFilter, setClassFilter] = React.useState<"all" | "0" | "1">("all");
  const [sortCol, setSortCol] = React.useState<"Time" | "Amount" | "V14">("Time");
  const [sortDesc, setSortDesc] = React.useState(false);

  const summaryQ = useQuery({ queryKey: ["dataset-summary"], queryFn: api.datasetSummary });
  const settingsQ = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const unit = settingsQ.data?.amount_unit_label || "units";

  const uploadMut = useMutation({
    mutationFn: api.uploadDataset,
    onSuccess: (data) => {
      setUploadError(null);
      setUploadSuccess(
        `Validated and loaded ${data.dataset_source} (${formatNumber(data.total_rows)} rows).`
      );
      qc.setQueryData(["dataset-summary"], data);
      qc.invalidateQueries({ queryKey: ["health"] });
    },
    onError: (err) => {
      setUploadSuccess(null);
      setUploadError(err instanceof ApiError ? err.message : "Upload failed.");
    },
  });

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setUploadError(null);
    setUploadSuccess(null);
    uploadMut.mutate(f);
    e.target.value = "";
  };

  const toggleSort = (col: "Time" | "Amount" | "V14") => {
    if (sortCol === col) setSortDesc((d) => !d);
    else {
      setSortCol(col);
      setSortDesc(true);
    }
  };

  const s = summaryQ.data;
  const filteredCorrs = (s?.top_correlations ?? []).filter((c) => {
    if (corrFilter === "positive") return c.correlation >= 0;
    if (corrFilter === "negative") return c.correlation < 0;
    return true;
  });

  const filteredRows = (s?.sample_rows ?? [])
    .filter((r) => {
      if (classFilter === "0") return r.Class === 0;
      if (classFilter === "1") return r.Class === 1;
      return true;
    })
    .slice()
    .sort((a, b) => {
      const av = Number(a[sortCol] ?? 0);
      const bv = Number(b[sortCol] ?? 0);
      return sortDesc ? bv - av : av - bv;
    });

  return (
    <div>
      <PageHeader
        eyebrow="02 · Data Audit"
        title="Dataset Explorer"
        description="Schema-validated CSV ingestion, duplicate & missing-value audit, class imbalance, and interactive correlations."
        actions={
          <>
            <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={handleFile} />
            <Button
              size="sm"
              onClick={() => fileRef.current?.click()}
              disabled={uploadMut.isPending}
            >
              <UploadCloud className="h-3.5 w-3.5" />
              {uploadMut.isPending ? "Validating CSV..." : "Upload CSV Dataset"}
            </Button>
          </>
        }
      />

      <PageGuide pageKey="dataset" />

      {uploadError ? <Alert variant="fraud" className="mb-4">{uploadError}</Alert> : null}
      {uploadSuccess ? <Alert variant="legit" className="mb-4">{uploadSuccess}</Alert> : null}

      {s?.preview_only ? (
        <Alert variant="warning" className="mb-4">
          Viewing natural-prevalence preview CSV ({s.dataset_source}). Upload a full labeled CSV for
          full exploratory analysis.
        </Alert>
      ) : null}

      {summaryQ.isLoading ? (
        <div className="grid gap-4 sm:grid-cols-4 mb-5">
          {[1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-24 w-full" />)}
        </div>
      ) : s ? (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 mb-5">
            <KpiCard
              label="Total Rows"
              value={formatNumber(s.total_rows)}
              sublabel={`${s.feature_count} input features · hash ${s.dataset_hash}`}
            />
            <KpiCard
              label="Fraud Class"
              value={s.fraud_count != null ? formatNumber(s.fraud_count) : "N/A"}
              sublabel={s.fraud_percentage != null ? `${s.fraud_percentage.toFixed(4)}% of total` : "Unlabeled"}
              tone="fraud"
            />
            <KpiCard
              label="Exact Duplicates"
              value={formatNumber(s.duplicate_rows)}
              sublabel={`${formatNumber(s.fraud_duplicates)} involve fraud rows (audited, not auto-dropped)`}
              tone={s.duplicate_rows > 0 ? "warning" : "legit"}
            />
            <KpiCard
              label="Missing Values"
              value={formatNumber(s.missing_values_total)}
              sublabel="Handled inside CV pipeline via median imputer"
              tone={s.missing_values_total > 0 ? "warning" : "legit"}
            />
          </div>

          <Alert variant="neutral" className="mb-5">
            <strong>Time feature note:</strong> {s.time_note}
          </Alert>

          <div className="grid gap-5 lg:grid-cols-2 mb-5">
            <Card>
              <CardHeader>
                <CardTitle>Amount Distribution (Clipped at P99)</CardTitle>
                <CardDescription>
                  Min {formatAmount(s.amount_stats.min, unit)} · Median{" "}
                  {formatAmount(s.amount_stats.median, unit)} · P99{" "}
                  {formatAmount(s.amount_stats.p99, unit)} · Max{" "}
                  {formatAmount(s.amount_stats.max, unit)}
                </CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={s.amount_histogram} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" vertical={false} />
                    <XAxis dataKey="label" tick={{ fill: "#5f5f57", fontSize: 10 }} interval={3} />
                    <YAxis tick={{ fill: "#5f5f57", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 12 }} />
                    <Bar dataKey="count" name="Transactions" fill="#114b3c" radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div>
                  <CardTitle>Top Correlations with Class</CardTitle>
                  <CardDescription>Filter by positive or negative linear relationship.</CardDescription>
                </div>
                <SegmentedTabs
                  value={corrFilter}
                  onChange={setCorrFilter}
                  options={[
                    { value: "all", label: "All" },
                    { value: "positive", label: "Pos (+)" },
                    { value: "negative", label: "Neg (−)" },
                  ]}
                />
              </CardHeader>
              <CardContent className="h-72">
                {filteredCorrs.length === 0 ? (
                  <div className="flex h-full items-center justify-center text-xs text-[var(--muted-foreground)]">
                    No matching correlations.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={filteredCorrs}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#5f5f57", fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" width={48} tick={{ fill: "#5f5f57", fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 12 }} />
                      <Bar dataKey="correlation" name="Pearson r" radius={[0, 2, 2, 0]}>
                        {filteredCorrs.map((entry, idx) => (
                          <Cell key={idx} fill={entry.correlation >= 0 ? "#b42318" : "#114b3c"} />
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
                <CardTitle>Sample Records Preview</CardTitle>
                <CardDescription>Click Time, Amount, or V14 headers to sort the preview rows.</CardDescription>
              </div>
              <div className="flex items-center gap-2">
                <SegmentedTabs
                  value={classFilter}
                  onChange={setClassFilter}
                  options={[
                    { value: "all", label: "All", count: s.sample_rows.length },
                    { value: "0", label: "Legit" },
                    { value: "1", label: "Fraud" },
                  ]}
                />
                <Badge variant="outline">{s.dataset_source}</Badge>
              </div>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="border-b border-[var(--border)] text-[10px] uppercase tracking-[0.06em] text-[var(--muted-foreground)]">
                  <tr>
                    {PREVIEW_COLS.map((c) => {
                      const sortable = c === "Time" || c === "Amount" || c === "V14";
                      return (
                        <th key={c} className="py-2 pr-3 font-medium">
                          {sortable ? (
                            <button
                              type="button"
                              onClick={() => toggleSort(c)}
                              className="inline-flex items-center gap-1 hover:text-[var(--foreground)] cursor-pointer"
                            >
                              {c}
                              <ArrowUpDown className="h-3 w-3" />
                            </button>
                          ) : (
                            c
                          )}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {filteredRows.length === 0 ? (
                    <tr>
                      <td colSpan={PREVIEW_COLS.length} className="py-6 text-center text-[var(--muted-foreground)]">
                        No rows in the first 25 preview records match this class filter.
                      </td>
                    </tr>
                  ) : (
                    filteredRows.slice(0, 20).map((row, idx) => (
                      <tr key={idx} className="hover:bg-[var(--background)]/70 transition-colors">
                        {PREVIEW_COLS.map((c) => (
                          <td key={c} className="py-2 pr-3">
                            {c === "Class" ? (
                              <Badge variant={row[c] === 1 ? "fraud" : "legit"}>{row[c] ?? "—"}</Badge>
                            ) : typeof row[c] === "number" ? (
                              row[c]!.toFixed(c === "Time" ? 0 : c === "Amount" ? 2 : 3)
                            ) : (
                              "—"
                            )}
                          </td>
                        ))}
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </>
      ) : null}
    </div>
  );
}
