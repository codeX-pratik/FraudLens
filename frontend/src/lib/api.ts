import type {
  AppSettingsResponse,
  BatchPredictResponse,
  DatasetSummary,
  EvaluateResponse,
  GlobalShapResponse,
  HealthResponse,
  LocalExplainResponse,
  ModelMetadata,
  MonitoringResponse,
  PredictResponse,
  SamplesResponse,
  TrainJobStatus,
  TransactionFeatures,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:8000/api";

export function getApiBaseUrl(): string {
  return API_BASE;
}

export class ApiError extends Error {
  status: number;
  code: string;
  details?: Record<string, unknown>;

  constructor(message: string, status: number, code = "API_ERROR", details?: Record<string, unknown>) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    let code = "API_ERROR";
    let details: Record<string, unknown> | undefined;
    try {
      const body = await res.json();
      const detail = body?.detail ?? body;
      if (typeof detail === "string") {
        message = detail;
      } else if (detail && typeof detail === "object") {
        message = detail.error || detail.message || message;
        code = detail.code || code;
        details = detail.details;
      }
    } catch {
      // Fallback to status text
    }
    throw new ApiError(message, res.status, code, details);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  datasetSummary: () => request<DatasetSummary>("/dataset/summary"),

  datasetSamples: () => request<SamplesResponse>("/dataset/samples"),

  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<DatasetSummary>("/dataset/upload", { method: "POST", body: fd });
  },

  listModels: () =>
    request<{ active_model_id: string | null; count: number; models: ModelMetadata[] }>("/models"),

  setActiveModel: (modelId: string) =>
    request<{ active_model_id: string; model: ModelMetadata }>("/models/active", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    }),

  startTraining: (payload: {
    models: string[];
    dataset_source: "default" | "uploaded";
    split_strategy: "stratified" | "chronological";
    duplicate_mode: "audit_only" | "remove_exact";
    imbalance: "class_weight" | "smote" | "none";
    cv_folds: number;
    tune: boolean;
    n_iter: number;
    calibrate: boolean;
    use_log_amount: boolean;
    use_time_cycle: boolean;
    auto_promote: boolean;
  }) =>
    request<{ job_id: string; status: string }>("/models/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  trainingStatus: (jobId: string) => request<TrainJobStatus>(`/models/train/${jobId}`),

  predictSingle: (transaction: TransactionFeatures) =>
    request<PredictResponse>("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transaction }),
    }),

  predictBatch: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<BatchPredictResponse>("/predict/batch", { method: "POST", body: fd });
  },

  batchDownloadUrl: (downloadPath: string) => {
    if (downloadPath.startsWith("http")) return downloadPath;
    const origin = API_BASE.replace(/\/api$/, "");
    return `${origin}${downloadPath}`;
  },

  sampleBatchCsvUrl: () => `${API_BASE}/predict/batch/sample-csv`,

  explainGlobal: () => request<GlobalShapResponse>("/explain/global"),

  explainLocal: (transaction: TransactionFeatures) =>
    request<LocalExplainResponse>("/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transaction }),
    }),

  evaluate: (groupId?: string) =>
    request<EvaluateResponse>(
      groupId ? `/evaluate?group_id=${encodeURIComponent(groupId)}` : "/evaluate"
    ),

  monitoring: () => request<MonitoringResponse>("/monitoring"),

  getSettings: () => request<AppSettingsResponse>("/settings"),

  updateSettings: (payload: {
    threshold_mode: "f1_optimal" | "cost_optimal" | "manual";
    decision_threshold_override: number | null;
    risk_low_max: number;
    risk_medium_max: number;
    risk_high_max: number;
    amount_unit_label: string;
    fp_review_cost: number;
    fn_cost_mode: "transaction_amount" | "fixed";
    fn_loss_multiplier: number;
    fixed_fn_cost: number;
    active_model_id?: string | null;
  }) =>
    request<AppSettingsResponse>("/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
