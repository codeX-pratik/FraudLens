"use client";

import * as React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Save } from "lucide-react";

import { api, ApiError, getApiBaseUrl } from "@/lib/api";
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
  Select,
} from "@/components/ui/primitives";
import { PageGuide, PageHeader, RiskGauge } from "@/components/shared";

interface SettingsDraft {
  thresholdMode?: "f1_optimal" | "cost_optimal" | "manual";
  manualThreshold?: string;
  riskLowMax?: string;
  riskMediumMax?: string;
  riskHighMax?: string;
  amountUnitLabel?: string;
  fpReviewCost?: string;
  fnCostMode?: "transaction_amount" | "fixed";
  fnLossMultiplier?: string;
  fixedFnCost?: string;
}

export default function SettingsPage() {
  const qc = useQueryClient();
  const settingsQ = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: api.listModels });
  const healthQ = useQuery({ queryKey: ["health"], queryFn: api.health });

  const [draft, setDraft] = React.useState<SettingsDraft>({});
  const [statusMsg, setStatusMsg] = React.useState<string | null>(null);
  const [errMsg, setErrMsg] = React.useState<string | null>(null);

  const s = settingsQ.data;
  const thresholdMode = draft.thresholdMode ?? s?.threshold_mode ?? "f1_optimal";
  const manualThreshold =
    draft.manualThreshold ?? String(s?.decision_threshold_override ?? 0.5);
  const riskLowMax = draft.riskLowMax ?? String(s?.risk_low_max ?? 0.2);
  const riskMediumMax = draft.riskMediumMax ?? String(s?.risk_medium_max ?? 0.5);
  const riskHighMax = draft.riskHighMax ?? String(s?.risk_high_max ?? 0.8);
  const amountUnitLabel = draft.amountUnitLabel ?? s?.amount_unit_label ?? "units";
  const fpReviewCost = draft.fpReviewCost ?? String(s?.fp_review_cost ?? 10);
  const fnCostMode = draft.fnCostMode ?? s?.fn_cost_mode ?? "transaction_amount";
  const fnLossMultiplier = draft.fnLossMultiplier ?? String(s?.fn_loss_multiplier ?? 1);
  const fixedFnCost = draft.fixedFnCost ?? String(s?.fixed_fn_cost ?? 150);

  const patchDraft = (patch: Partial<SettingsDraft>) =>
    setDraft((prev) => ({ ...prev, ...patch }));

  const saveMut = useMutation({
    mutationFn: api.updateSettings,
    onSuccess: (data) => {
      setErrMsg(null);
      setDraft({});
      setStatusMsg(
        `Saved settings. Effective threshold is ${data.effective_threshold.toFixed(4)} (${data.effective_threshold_mode}).`
      );
      qc.setQueryData(["settings"], data);
      qc.invalidateQueries({ queryKey: ["evaluate"] });
      qc.invalidateQueries({ queryKey: ["monitoring"] });
    },
    onError: (err) => {
      setStatusMsg(null);
      setErrMsg(err instanceof ApiError ? err.message : "Failed to save settings.");
    },
  });

  const activeMut = useMutation({
    mutationFn: api.setActiveModel,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["health"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["settings"] });
      qc.invalidateQueries({ queryKey: ["evaluate"] });
      qc.invalidateQueries({ queryKey: ["shap-global"] });
      setStatusMsg("Active model switched successfully.");
    },
    onError: (err) => setErrMsg(err instanceof ApiError ? err.message : "Model switch failed."),
  });

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    saveMut.mutate({
      threshold_mode: thresholdMode,
      decision_threshold_override:
        thresholdMode === "manual" ? Number(manualThreshold) : null,
      risk_low_max: Number(riskLowMax),
      risk_medium_max: Number(riskMediumMax),
      risk_high_max: Number(riskHighMax),
      amount_unit_label: amountUnitLabel.trim() || "units",
      fp_review_cost: Number(fpReviewCost),
      fn_cost_mode: fnCostMode,
      fn_loss_multiplier: Number(fnLossMultiplier),
      fixed_fn_cost: Number(fixedFnCost),
    });
  };

  return (
    <div>
      <PageHeader
        eyebrow="08 · Configuration"
        title="Settings"
        description="Configure decision threshold precedence, unit-neutral cost assumptions, risk tier cutoffs, and the active served model."
      />

      <PageGuide pageKey="settings" />

      {statusMsg ? (
        <Alert variant="legit" className="mb-4">
          {statusMsg}
        </Alert>
      ) : null}
      {errMsg ? (
        <Alert variant="fraud" className="mb-4">
          {errMsg}
        </Alert>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-12">
        <form onSubmit={handleSave} className="lg:col-span-8 space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Decision Threshold & Risk Tier Cutoffs</CardTitle>
              <CardDescription>
                Switching active models preserves your threshold mode automatically.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <Label>Threshold Mode</Label>
                  <Select
                    value={thresholdMode}
                    onChange={(e) =>
                      patchDraft({
                        thresholdMode: e.target.value as "f1_optimal" | "cost_optimal" | "manual",
                      })
                    }
                  >
                    <option value="f1_optimal">f1_optimal (model OOF F1 peak)</option>
                    <option value="cost_optimal">cost_optimal (live cost assumptions)</option>
                    <option value="manual">manual override</option>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label>Manual Threshold Override (0–1)</Label>
                  <Input
                    type="number"
                    step="0.005"
                    min="0"
                    max="1"
                    value={manualThreshold}
                    disabled={thresholdMode !== "manual"}
                    onChange={(e) => patchDraft({ manualThreshold: e.target.value })}
                  />
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <div className="space-y-1.5">
                  <Label>LOW max (&lt;)</Label>
                  <Input
                    type="number"
                    step="0.01"
                    value={riskLowMax}
                    onChange={(e) => patchDraft({ riskLowMax: e.target.value })}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label>MEDIUM max (&lt;)</Label>
                  <Input
                    type="number"
                    step="0.01"
                    value={riskMediumMax}
                    onChange={(e) => patchDraft({ riskMediumMax: e.target.value })}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label>HIGH max (&lt;)</Label>
                  <Input
                    type="number"
                    step="0.01"
                    value={riskHighMax}
                    onChange={(e) => patchDraft({ riskHighMax: e.target.value })}
                  />
                </div>
              </div>

              <div className="rounded-sm border border-[var(--border)] bg-[var(--background)] p-4">
                <RiskGauge
                  score={
                    thresholdMode === "manual"
                      ? Number(manualThreshold) || 0
                      : s?.effective_threshold ?? 0.5
                  }
                  threshold={
                    thresholdMode === "manual"
                      ? Number(manualThreshold) || 0
                      : s?.effective_threshold ?? 0.5
                  }
                  lowMax={Math.max(0.05, Math.min(0.9, Number(riskLowMax) || 0.2))}
                  mediumMax={Math.max(0.1, Math.min(0.95, Number(riskMediumMax) || 0.5))}
                  highMax={Math.max(0.15, Math.min(0.99, Number(riskHighMax) || 0.8))}
                  label="Live threshold & risk band preview"
                />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Configurable Cost Assumptions (Unit-Neutral)</CardTitle>
              <CardDescription>
                {s?.cost_disclaimer ||
                  "Transaction Amount is used as a configurable proxy for fraud loss, not confirmed loss or USD."}
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label>Amount Unit Label</Label>
                <Input
                  value={amountUnitLabel}
                  onChange={(e) => patchDraft({ amountUnitLabel: e.target.value })}
                  placeholder="units"
                />
              </div>
              <div className="space-y-1.5">
                <Label>FP Review Cost ({amountUnitLabel || "units"})</Label>
                <Input
                  type="number"
                  step="0.5"
                  min="0"
                  value={fpReviewCost}
                  onChange={(e) => patchDraft({ fpReviewCost: e.target.value })}
                />
              </div>
              <div className="space-y-1.5">
                <Label>FN Loss Mode</Label>
                <Select
                  value={fnCostMode}
                  onChange={(e) =>
                    patchDraft({
                      fnCostMode: e.target.value as "transaction_amount" | "fixed",
                    })
                  }
                >
                  <option value="transaction_amount">Transaction Amount × multiplier</option>
                  <option value="fixed">Fixed loss per missed fraud</option>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label>
                  {fnCostMode === "fixed"
                    ? `Fixed FN Cost (${amountUnitLabel || "units"})`
                    : "FN Loss Multiplier"}
                </Label>
                {fnCostMode === "fixed" ? (
                  <Input
                    type="number"
                    step="1"
                    min="0"
                    value={fixedFnCost}
                    onChange={(e) => patchDraft({ fixedFnCost: e.target.value })}
                  />
                ) : (
                  <Input
                    type="number"
                    step="0.1"
                    min="0"
                    value={fnLossMultiplier}
                    onChange={(e) => patchDraft({ fnLossMultiplier: e.target.value })}
                  />
                )}
              </div>
            </CardContent>
          </Card>

          <Button type="submit" disabled={saveMut.isPending}>
            <Save className="h-4 w-4" />
            {saveMut.isPending ? "Saving..." : "Save Settings"}
          </Button>
        </form>

        <div className="lg:col-span-4 space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Active Served Model</CardTitle>
              <CardDescription>Only one model artifact is held in RAM at a time.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <Select
                value={modelsQ.data?.active_model_id ?? ""}
                onChange={(e) => activeMut.mutate(e.target.value)}
                disabled={activeMut.isPending}
              >
                {(modelsQ.data?.models ?? []).map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.model_name} ({m.run_id})
                  </option>
                ))}
              </Select>
              {s ? (
                <div className="text-xs space-y-1 text-[var(--muted-foreground)] tabular-nums">
                  <div>
                    Effective threshold:{" "}
                    <strong className="text-[var(--foreground)]">
                      {s.effective_threshold.toFixed(4)}
                    </strong>{" "}
                    ({s.effective_threshold_mode})
                  </div>
                  {s.live_cost_optimal_threshold != null ? (
                    <div>
                      Live cost-optimal:{" "}
                      <strong>{s.live_cost_optimal_threshold.toFixed(4)}</strong>
                    </div>
                  ) : null}
                </div>
              ) : null}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Backend Environment</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-[var(--muted-foreground)]">API Status</span>
                <Badge variant={healthQ.isSuccess ? "legit" : "fraud"}>
                  {healthQ.isSuccess ? "ONLINE" : "OFFLINE"}
                </Badge>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[var(--muted-foreground)]">API Base URL</span>
                <span className="font-mono text-[10px] truncate">{getApiBaseUrl()}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--muted-foreground)]">Architecture</span>
                <span>Database-free</span>
              </div>
              <Alert variant="neutral" className="mt-2">
                Because deployment filesystems may be ephemeral, prediction exports should be
                downloaded immediately.
              </Alert>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
