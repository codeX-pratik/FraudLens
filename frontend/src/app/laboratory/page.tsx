"use client";

import * as React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CheckCircle2, Play } from "lucide-react";

import { api, ApiError } from "@/lib/api";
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
  Label,
  ProgressBar,
  Select,
} from "@/components/ui/primitives";
import { PageGuide, PageHeader, SegmentedTabs } from "@/components/shared";

const ALL_MODELS = [
  { key: "logistic_regression", label: "Logistic Regression" },
  { key: "decision_tree", label: "Decision Tree" },
  { key: "random_forest", label: "Random Forest" },
  { key: "xgboost", label: "XGBoost" },
  { key: "isolation_forest", label: "Isolation Forest (Unsupervised)" },
];

export default function LaboratoryPage() {
  const qc = useQueryClient();
  const [groupId, setGroupId] = React.useState<string | undefined>(undefined);
  const [selectedModelKey, setSelectedModelKey] = React.useState<string | null>(null);
  const [manualSliderThreshold, setManualSliderThreshold] = React.useState<number | null>(null);
  const [curveFilter, setCurveFilter] = React.useState<"all" | "pr" | "roc" | "cal">("all");

  // Training form state
  const [models, setModels] = React.useState<string[]>(["xgboost", "random_forest"]);
  const [splitStrategy, setSplitStrategy] = React.useState<"stratified" | "chronological">("stratified");
  const [duplicateMode, setDuplicateMode] = React.useState<"audit_only" | "remove_exact">("audit_only");
  const [imbalance, setImbalance] = React.useState<"class_weight" | "smote" | "none">("class_weight");
  const [calibrate, setCalibrate] = React.useState(true);
  const [tune, setTune] = React.useState(false);
  const [useLogAmount, setUseLogAmount] = React.useState(false);
  const [useTimeCycle, setUseTimeCycle] = React.useState(false);
  const [autoPromote, setAutoPromote] = React.useState(false);
  const [datasetSource, setDatasetSource] = React.useState<"default" | "uploaded">("default");
  const [jobId, setJobId] = React.useState<string | null>(null);
  const [trainErr, setTrainErr] = React.useState<string | null>(null);

  const evalQ = useQuery({
    queryKey: ["evaluate", groupId],
    queryFn: () => api.evaluate(groupId),
  });

  const jobQ = useQuery({
    queryKey: ["train-job", jobId],
    queryFn: () => api.trainingStatus(jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      return st === "completed" || st === "failed" ? false : 2000;
    },
  });

  React.useEffect(() => {
    if (jobQ.data?.status === "completed") {
      qc.invalidateQueries({ queryKey: ["evaluate"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      qc.invalidateQueries({ queryKey: ["shap-global"] });
    }
  }, [jobQ.data?.status, qc]);

  const trainMut = useMutation({
    mutationFn: api.startTraining,
    onSuccess: (res) => {
      setTrainErr(null);
      setJobId(res.job_id);
    },
    onError: (err) => {
      setTrainErr(err instanceof ApiError ? err.message : "Failed to start training.");
    },
  });

  const activateMut = useMutation({
    mutationFn: api.setActiveModel,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["evaluate"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["shap-global"] });
    },
  });

  const selectedGroup = evalQ.data?.selected_group;
  const supervised = selectedGroup?.supervised_models ?? [];
  const unsupervised = selectedGroup?.unsupervised_models ?? [];
  const costInfo = evalQ.data?.cost_assumptions;

  const focusedModel =
    supervised.find((m) => m.model_id === selectedModelKey) ?? supervised[0] ?? null;

  const sliderThreshold =
    manualSliderThreshold ?? focusedModel?.evaluation.threshold_used ?? 0.5;
  const setSliderThreshold = (val: number) => setManualSliderThreshold(val);

  const curve = focusedModel?.evaluation.threshold_curve ?? [];
  const sliderRow =
    curve.length > 0
      ? curve.reduce((best, r) =>
          Math.abs(r.threshold - sliderThreshold) < Math.abs(best.threshold - sliderThreshold)
            ? r
            : best
        )
      : null;

  const toggleModel = (key: string) => {
    setModels((prev) => (prev.includes(key) ? prev.filter((m) => m !== key) : [...prev, key]));
  };

  return (
    <div>
      <PageHeader
        eyebrow="06 · Experiments & Evaluation"
        title="Model Laboratory"
        description="Train background experiments, compare compatible runs using AP and trapezoidal PR-AUC, inspect calibration curves, and explore threshold cost trade-offs."
        actions={
          evalQ.data?.groups?.length ? (
            <Select
              value={groupId ?? selectedGroup?.group_id ?? ""}
              onChange={(e) => setGroupId(e.target.value)}
              className="w-72 text-xs"
            >
              {evalQ.data.groups.map((g) => (
                <option key={g.group_id} value={g.group_id}>
                  {g.split_strategy} · {g.duplicate_mode} · {formatNumber(g.dataset_rows)} rows ({g.model_count})
                </option>
              ))}
            </Select>
          ) : null
        }
      />

      <PageGuide pageKey="laboratory" />

      {evalQ.data?.metric_note ? (
        <Alert variant="neutral" className="mb-5">
          {evalQ.data.metric_note}
        </Alert>
      ) : null}

      {/* Supervised leaderboard */}
      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Supervised Leaderboard (Compatible Group)</CardTitle>
          <CardDescription>
            {selectedGroup
              ? `Source: ${selectedGroup.dataset_source} · Split: ${selectedGroup.split_strategy} · Duplicates: ${selectedGroup.duplicate_mode}`
              : "Train models below to populate evaluations."}
          </CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <tr>
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="py-2 pr-3 font-medium">AP (Headline)</th>
                <th className="py-2 pr-3 font-medium">PR-AUC (Trap.)</th>
                <th className="py-2 pr-3 font-medium">ROC-AUC</th>
                <th className="py-2 pr-3 font-medium">Precision</th>
                <th className="py-2 pr-3 font-medium">Recall</th>
                <th className="py-2 pr-3 font-medium">F1</th>
                <th className="py-2 pr-3 font-medium">Brier</th>
                <th className="py-2 pr-3 font-medium">Latency/1k</th>
                <th className="py-2 pr-3 font-medium">Size</th>
                <th className="py-2 pr-3 font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {supervised.map((m) => (
                <tr
                  key={m.model_id}
                  onClick={() => {
                    setSelectedModelKey(m.model_id);
                    setManualSliderThreshold(null);
                  }}
                  className={
                    focusedModel?.model_id === m.model_id
                      ? "bg-[var(--surface)] cursor-pointer"
                      : "hover:bg-[var(--surface)]/60 cursor-pointer"
                  }
                >
                  <td className="py-2.5 pr-3">
                    <div className="font-medium flex items-center gap-1.5">
                      {m.model_name}
                      {m.is_active ? (
                        <Badge variant="legit">
                          <CheckCircle2 className="h-3 w-3 mr-1" />
                          Active
                        </Badge>
                      ) : null}
                    </div>
                    <div className="text-[10px] text-[var(--muted-foreground)]">
                      {m.imbalance_strategy} · {m.is_calibrated ? "calibrated" : "uncalibrated"}
                    </div>
                  </td>
                  <td className="py-2.5 pr-3 font-semibold text-[var(--primary)]">
                    {m.evaluation.average_precision.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-3">{m.evaluation.pr_auc_trapezoid.toFixed(4)}</td>
                  <td className="py-2.5 pr-3">{m.evaluation.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 pr-3">{m.evaluation.precision.toFixed(4)}</td>
                  <td className="py-2.5 pr-3">{m.evaluation.recall.toFixed(4)}</td>
                  <td className="py-2.5 pr-3">{m.evaluation.f1.toFixed(4)}</td>
                  <td className="py-2.5 pr-3">{m.evaluation.brier_score?.toFixed(4) ?? "—"}</td>
                  <td className="py-2.5 pr-3">{formatLatency(m.evaluation.latency_ms_per_1k)}</td>
                  <td className="py-2.5 pr-3">{m.artifact_size_kb.toFixed(0)} KB</td>
                  <td className="py-2.5 pr-3" onClick={(e) => e.stopPropagation()}>
                    <Button
                      size="sm"
                      variant={m.is_active ? "ghost" : "outline"}
                      disabled={m.is_active || activateMut.isPending}
                      onClick={() => activateMut.mutate(m.model_id)}
                    >
                      {m.is_active ? "Loaded" : "Set Active"}
                    </Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Focused model curves + interactive cost threshold slider */}
      {focusedModel ? (
        <div className="space-y-3 mb-5">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] uppercase tracking-[0.08em] text-[var(--muted-foreground)]">
              Evaluation Curves — {focusedModel.model_name}
            </span>
            <SegmentedTabs
              value={curveFilter}
              onChange={setCurveFilter}
              options={[
                { value: "all", label: "All curves" },
                { value: "pr", label: "PR" },
                { value: "roc", label: "ROC" },
                { value: "cal", label: "Calibration" },
              ]}
            />
          </div>
          <div className={curveFilter === "all" ? "grid gap-5 lg:grid-cols-3" : "grid gap-5"}>
            {curveFilter === "all" || curveFilter === "pr" ? (
              <Card>
                <CardHeader>
                  <CardTitle>Precision–Recall Curve</CardTitle>
                  <CardDescription>{focusedModel.model_name} (untouched test split)</CardDescription>
                </CardHeader>
                <CardContent className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={focusedModel.evaluation.pr_curve}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" />
                      <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 11 }} />
                      <Line type="monotone" dataKey="y" name="Precision" stroke="#114b3c" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            ) : null}

            {curveFilter === "all" || curveFilter === "roc" ? (
              <Card>
                <CardHeader>
                  <CardTitle>ROC Curve</CardTitle>
                  <CardDescription>ROC-AUC: {focusedModel.evaluation.roc_auc.toFixed(4)}</CardDescription>
                </CardHeader>
                <CardContent className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={focusedModel.evaluation.roc_curve}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" />
                      <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 11 }} />
                      <Line type="monotone" dataKey="y" name="TPR" stroke="#9a6700" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            ) : null}

            {curveFilter === "all" || curveFilter === "cal" ? (
              <Card>
                <CardHeader>
                  <CardTitle>Calibration Reliability Curve</CardTitle>
                  <CardDescription>
                    Brier: {focusedModel.evaluation.brier_score?.toFixed(5) ?? "—"} (
                    {focusedModel.is_calibrated ? "Platt calibrated" : "uncalibrated"})
                  </CardDescription>
                </CardHeader>
                <CardContent className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={focusedModel.evaluation.reliability_curve ?? []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5df" />
                      <XAxis dataKey="mean_predicted" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#5f5f57" }} />
                      <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#dcdcd6", fontSize: 11 }} />
                      <Line type="monotone" dataKey="fraction_positive" name="Actual Pos. Rate" stroke="#114b3c" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Threshold & cost explorer */}
      {focusedModel && sliderRow ? (
        <Card className="mb-6">
          <CardHeader>
            <CardTitle>Interactive Validation Threshold & Cost Explorer</CardTitle>
            <CardDescription>
              Explores OOF validation predictions (never test labels). {costInfo?.note}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center gap-4">
              <Label className="w-48 tabular-nums">Threshold: {sliderThreshold.toFixed(3)}</Label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.005}
                value={sliderThreshold}
                onChange={(e) => setSliderThreshold(Number(e.target.value))}
                className="flex-1 accent-[#114b3c]"
              />
              <Button
                variant="outline"
                size="sm"
                onClick={() => setSliderThreshold(focusedModel.f1_optimal_threshold)}
              >
                F1 Opt ({focusedModel.f1_optimal_threshold.toFixed(3)})
              </Button>
              {focusedModel.evaluation.live_cost_optimal_threshold != null ? (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    setSliderThreshold(focusedModel.evaluation.live_cost_optimal_threshold!)
                  }
                >
                  Cost Opt ({focusedModel.evaluation.live_cost_optimal_threshold.toFixed(3)})
                </Button>
              ) : null}
            </div>
            <div className="grid gap-3 sm:grid-cols-5 text-xs tabular-nums">
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
                <div className="text-[var(--muted-foreground)]">Precision</div>
                <div className="mt-1 text-lg font-semibold">{formatPct(sliderRow.precision, 2)}</div>
              </div>
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
                <div className="text-[var(--muted-foreground)]">Recall</div>
                <div className="mt-1 text-lg font-semibold">{formatPct(sliderRow.recall, 2)}</div>
              </div>
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
                <div className="text-[var(--muted-foreground)]">F1 Score</div>
                <div className="mt-1 text-lg font-semibold">{sliderRow.f1.toFixed(4)}</div>
              </div>
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
                <div className="text-[var(--muted-foreground)]">OOF FP / FN</div>
                <div className="mt-1 text-lg font-semibold">
                  <span className="text-[var(--warning)]">{sliderRow.fp}</span> /{" "}
                  <span className="text-[var(--fraud)]">{sliderRow.fn}</span>
                </div>
              </div>
              <div className="rounded-sm border border-[var(--border)] bg-[var(--background)] p-3">
                <div className="text-[var(--muted-foreground)]">
                  Est. Cost ({costInfo?.amount_unit_label || "units"})
                </div>
                <div className="mt-1 text-lg font-semibold">
                  {sliderRow.estimated_cost != null
                    ? formatNumber(sliderRow.estimated_cost, 1)
                    : "—"}
                </div>
              </div>
            </div>
            {/* Live Confusion Matrix Grid */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 text-xs tabular-nums">
              <div className="rounded-sm border border-[var(--legit-border)] bg-[var(--legit-soft)] px-3 py-2">
                <span className="font-mono text-[10px] text-[var(--legit)] block">TN (Legit OK)</span>
                <strong className="text-base">{formatNumber(sliderRow.tn)}</strong>
              </div>
              <div className="rounded-sm border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-2">
                <span className="font-mono text-[10px] text-[var(--warning)] block">FP (False Alert)</span>
                <strong className="text-base">{formatNumber(sliderRow.fp)}</strong>
              </div>
              <div className="rounded-sm border border-[var(--fraud-border)] bg-[var(--fraud-soft)] px-3 py-2">
                <span className="font-mono text-[10px] text-[var(--fraud)] block">FN (Missed Fraud)</span>
                <strong className="text-base">{formatNumber(sliderRow.fn)}</strong>
              </div>
              <div className="rounded-sm border border-[var(--legit-border)] bg-[var(--legit-soft)] px-3 py-2">
                <span className="font-mono text-[10px] text-[var(--legit)] block">TP (Caught Fraud)</span>
                <strong className="text-base">{formatNumber(sliderRow.tp)}</strong>
              </div>
            </div>
          </CardContent>
        </Card>
      ) : null}

      {/* Separate Unsupervised panel */}
      {unsupervised.length > 0 ? (
        <Card className="mb-6">
          <CardHeader>
            <CardTitle>Unsupervised Anomaly Detection (Isolation Forest — Separate)</CardTitle>
            <CardDescription>
              Fit without Class labels. Metrics vs. held-out Class are reference-only.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {unsupervised.map((m) => (
              <div key={m.model_id} className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold">{m.model_name}</span>
                    <Badge variant="warning">anomaly_score</Badge>
                    {m.is_active ? <Badge variant="legit">Active</Badge> : null}
                  </div>
                  <div className="flex flex-wrap gap-4">
                    <span>AP (ref): <strong>{m.evaluation.average_precision.toFixed(4)}</strong></span>
                    <span>PR-AUC Trap (ref): <strong>{m.evaluation.pr_auc_trapezoid.toFixed(4)}</strong></span>
                    <span>ROC-AUC (ref): <strong>{m.evaluation.roc_auc.toFixed(4)}</strong></span>
                    <span>F1 (ref): <strong>{m.evaluation.f1.toFixed(4)}</strong></span>
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={m.is_active || activateMut.isPending}
                      onClick={() => activateMut.mutate(m.model_id)}
                    >
                      {m.is_active ? "Loaded" : "Set Active"}
                    </Button>
                  </div>
                </div>
                {m.evaluation.note ? <Alert variant="neutral">{m.evaluation.note}</Alert> : null}
              </div>
            ))}
          </CardContent>
        </Card>
      ) : null}

      {/* Background training launcher */}
      <Card>
        <CardHeader>
          <CardTitle>Launch Background Training Run</CardTitle>
          <CardDescription>
            Runs in a background thread without blocking ordinary predictions (1 concurrent job max).
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {trainErr ? <Alert variant="fraud">{trainErr}</Alert> : null}

          <div className="flex flex-wrap gap-2">
            {ALL_MODELS.map((m) => (
              <Button
                key={m.key}
                type="button"
                size="sm"
                variant={models.includes(m.key) ? "default" : "outline"}
                onClick={() => toggleModel(m.key)}
              >
                {m.label}
              </Button>
            ))}
          </div>

          <div className="grid gap-4 sm:grid-cols-4">
            <div className="space-y-1">
              <Label>Dataset Source</Label>
              <Select value={datasetSource} onChange={(e) => setDatasetSource(e.target.value as "default" | "uploaded")}>
                <option value="default">Default (creditcard.csv)</option>
                <option value="uploaded">Uploaded CSV</option>
              </Select>
            </div>
            <div className="space-y-1">
              <Label>Split Strategy</Label>
              <Select value={splitStrategy} onChange={(e) => setSplitStrategy(e.target.value as "stratified" | "chronological")}>
                <option value="stratified">Stratified (80/20)</option>
                <option value="chronological">Chronological (Time order)</option>
              </Select>
            </div>
            <div className="space-y-1">
              <Label>Duplicate Mode</Label>
              <Select value={duplicateMode} onChange={(e) => setDuplicateMode(e.target.value as "audit_only" | "remove_exact")}>
                <option value="audit_only">audit_only (preserve)</option>
                <option value="remove_exact">remove_exact (pre-split)</option>
              </Select>
            </div>
            <div className="space-y-1">
              <Label>Imbalance Handling</Label>
              <Select value={imbalance} onChange={(e) => setImbalance(e.target.value as "class_weight" | "smote" | "none")}>
                <option value="class_weight">Model-native class weights</option>
                <option value="smote">SMOTE (inside CV folds)</option>
                <option value="none">None (ablation)</option>
              </Select>
            </div>
          </div>

          <div className="flex flex-wrap gap-4 text-xs">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={calibrate} onChange={(e) => setCalibrate(e.target.checked)} />
              Platt calibration
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={tune} onChange={(e) => setTune(e.target.checked)} />
              RandomizedSearch tuning
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useLogAmount} onChange={(e) => setUseLogAmount(e.target.checked)} />
              Add log_amount
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useTimeCycle} onChange={(e) => setUseTimeCycle(e.target.checked)} />
              Experimental elapsed Time cycle (sin/cos)
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={autoPromote} onChange={(e) => setAutoPromote(e.target.checked)} />
              Auto-promote best AP model
            </label>
          </div>

          <Button
            onClick={() =>
              trainMut.mutate({
                models,
                dataset_source: datasetSource,
                split_strategy: splitStrategy,
                duplicate_mode: duplicateMode,
                imbalance,
                cv_folds: 3,
                tune,
                n_iter: 6,
                calibrate,
                use_log_amount: useLogAmount,
                use_time_cycle: useTimeCycle,
                auto_promote: autoPromote,
              })
            }
            disabled={models.length === 0 || trainMut.isPending || jobQ.data?.status === "running"}
          >
            <Play className="h-3.5 w-3.5" />
            Start Training Job
          </Button>

          {jobQ.data ? (
            <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-4 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-medium">
                  Job {jobQ.data.job_id} — {jobQ.data.status.toUpperCase()} ({jobQ.data.stage})
                </span>
                <span className="tabular-nums text-[var(--muted-foreground)]">
                  {jobQ.data.progress_pct}% · {jobQ.data.elapsed_sec.toFixed(1)}s
                </span>
              </div>
              <ProgressBar value={jobQ.data.progress_pct} />
              <div className="text-[var(--muted-foreground)]">{jobQ.data.message}</div>
              {jobQ.data.error ? <Alert variant="fraud">{jobQ.data.error}</Alert> : null}
            </div>
          ) : null}
        </CardContent>
      </Card>
    </div>
  );
}
