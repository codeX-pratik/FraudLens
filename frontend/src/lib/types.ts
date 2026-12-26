export const FEATURE_COLUMNS = [
  "Time",
  "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
  "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
  "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
  "Amount",
] as const;

export type FeatureKey = (typeof FEATURE_COLUMNS)[number];
export type TransactionFeatures = Record<FeatureKey, number>;

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  active_model_id: string | null;
  active_model_name: string | null;
  is_unsupervised: boolean | null;
  dataset_source: string | null;
  dataset_preview_only: boolean;
  uptime_sec: number;
  version: string;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  label: string;
  count: number;
}

export interface TimeBin {
  bin_start_sec: number;
  bin_end_sec: number;
  label: string;
  total_count: number;
  fraud_count: number;
}

export interface DatasetSummary {
  dataset_source: string;
  dataset_hash: string;
  preview_only: boolean;
  synthetic_prior: boolean;
  has_target: boolean;
  total_rows: number;
  feature_count: number;
  fraud_count: number | null;
  legitimate_count: number | null;
  fraud_percentage: number | null;
  missing_values_total: number;
  missing_by_column: Record<string, number>;
  duplicate_rows: number;
  fraud_duplicates: number;
  amount_stats: {
    min: number;
    max: number;
    mean: number;
    median: number;
    std: number;
    p95: number;
    p99: number;
  };
  amount_stats_by_class: Record<string, { mean: number; median: number; max: number; sum: number }>;
  amount_histogram: HistogramBin[];
  time_distribution: TimeBin[];
  time_note: string;
  top_correlations: Array<{ feature: string; correlation: number }>;
  sample_rows: Array<Record<string, number | null>>;
}

export interface SamplePreset {
  label: string;
  actual_class: number;
  model_score: number;
  features: TransactionFeatures;
}

export interface SamplesResponse {
  source: string;
  presets: Record<string, SamplePreset>;
}

export interface ModelMetadata {
  model_id: string;
  run_id: string;
  model_key: string;
  model_name: string;
  is_unsupervised: boolean;
  is_calibrated: boolean;
  calibration_method?: string | null;
  score_type: "calibrated_probability" | "uncalibrated_probability" | "anomaly_score";
  f1_optimal_threshold: number;
  cost_optimal_threshold: number;
  imbalance_strategy: string;
  split_strategy: string;
  duplicate_mode: string;
  dataset_source: string;
  dataset_hash: string;
  train_rows: number;
  test_rows: number;
  train_time_sec: number;
  artifact_size_kb: number;
  trained_at: string;
  is_active?: boolean;
  best_params?: Record<string, string | number>;
}

export interface XYPoint {
  x: number;
  y: number;
}

export interface ThresholdRow {
  threshold: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  precision: number;
  recall: number;
  f1: number;
  fn_amount_sum: number;
  estimated_cost?: number;
}

export interface ModelEvaluation {
  is_unsupervised: boolean;
  reference_only?: boolean;
  score_type?: string;
  average_precision: number;
  pr_auc_trapezoid: number;
  roc_auc: number;
  precision: number;
  recall: number;
  f1: number;
  brier_score?: number;
  threshold_used?: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  latency_ms_per_1k: number;
  artifact_size_kb: number;
  pr_curve: XYPoint[];
  roc_curve: XYPoint[];
  reliability_curve?: Array<{ mean_predicted: number; fraction_positive: number }>;
  threshold_curve?: ThresholdRow[];
  live_cost_optimal_threshold?: number;
  live_cost_optimal_value?: number;
  note?: string;
}

export interface EvaluatedModel extends ModelMetadata {
  evaluation: ModelEvaluation;
}

export interface EvaluationGroupSummary {
  group_id: string;
  dataset_source: string;
  dataset_hash: string;
  split_strategy: string;
  duplicate_mode: string;
  dataset_rows: number;
  model_count: number;
}

export interface EvaluateResponse {
  groups: EvaluationGroupSummary[];
  selected_group: {
    group_id: string;
    dataset_source: string;
    dataset_hash: string;
    split_strategy: string;
    duplicate_mode: string;
    dataset_rows: number;
    supervised_models: EvaluatedModel[];
    unsupervised_models: EvaluatedModel[];
  } | null;
  cost_assumptions: {
    amount_unit_label: string;
    fp_review_cost: number;
    fn_cost_mode: "transaction_amount" | "fixed";
    fn_loss_multiplier: number;
    fixed_fn_cost: number;
    note: string;
  };
  metric_note: string;
}

export interface PredictResponse {
  prediction_id: string;
  score: number;
  fraud_probability: number | null;
  anomaly_score: number | null;
  score_type: "calibrated_probability" | "uncalibrated_probability" | "anomaly_score";
  is_calibrated: boolean;
  is_unsupervised: boolean;
  prediction: number;
  prediction_label: "legitimate" | "fraud" | "anomalous" | "normal";
  risk_category: string;
  threshold_used: number;
  threshold_mode: string;
  manual_threshold_override_active: boolean;
  model_id: string;
  model_key: string;
  model_name: string;
  latency_ms: number;
  timestamp: string;
  notice: string | null;
}

export interface DriftFeatureReport {
  feature: string;
  psi: number;
  ks_stat: number | null;
  ks_pvalue: number | null;
  severity: "stable" | "moderate" | "significant";
  reference_mean: number;
  incoming_mean: number;
  mean_shift_z: number;
  bins: Array<{ label: string; reference_pct: number; incoming_pct: number }>;
}

export interface DriftReport {
  status: "ok" | "insufficient_data" | "no_reference";
  sample_count: number;
  min_samples_required: number;
  overall_severity: string;
  features: DriftFeatureReport[];
  note: string;
  source_file?: string;
  computed_at?: string;
}

export interface BatchPredictResponse {
  download_id: string;
  download_url: string;
  filename: string;
  total_processed: number;
  predicted_fraud: number;
  predicted_legitimate: number;
  fraud_rate_pct: number;
  risk_distribution: Record<string, number>;
  score_type: string;
  is_unsupervised: boolean;
  is_calibrated: boolean;
  threshold_used: number;
  threshold_mode: string;
  manual_threshold_override_active: boolean;
  model_id: string;
  model_name: string;
  latency_ms: number;
  drift_snapshot: DriftReport;
  preview_rows: Array<Record<string, string | number>>;
  preview_truncated: boolean;
  ephemeral_notice: string;
}

export interface GlobalShapResponse {
  model_id: string;
  model_name: string;
  model_key: string;
  is_unsupervised: boolean;
  output_units: string;
  base_value: number;
  sample_rows: number;
  global_importance: Array<{ feature: string; mean_abs_shap: number }>;
  beeswarm_points: Array<{
    feature: string;
    rank: number;
    shap_value: number;
    feature_value: number;
    normalized_value: number;
  }>;
  disclaimer: string;
  notice: string | null;
}

export interface ShapContribution {
  feature: string;
  raw_feature: string;
  feature_value: number;
  contribution: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface LocalExplainResponse {
  model_id: string;
  model_key: string;
  model_name: string;
  is_unsupervised: boolean;
  is_calibrated: boolean;
  output_units: string;
  base_value: number;
  base_model_output: number;
  base_probability: number | null;
  calibrated_probability: number | null;
  contributions: ShapContribution[];
  top_positive: ShapContribution[];
  top_negative: ShapContribution[];
  disclaimer: string;
  calibration_note: string | null;
  notice: string | null;
}

export interface MonitoringResponse {
  model_loaded: boolean;
  active_model: {
    model_id: string;
    model_key: string;
    model_name: string;
    trained_at: string;
    dataset_source: string;
    split_strategy: string;
    duplicate_mode: string;
    imbalance_strategy: string;
    is_calibrated: boolean;
    is_unsupervised: boolean;
    artifact_size_kb: number;
    threshold_used: number;
    threshold_mode: string;
    manual_threshold_override_active: boolean;
  } | null;
  prediction_totals: {
    total: number;
    fraud_or_anomalous: number;
    legitimate_or_normal: number;
    fraud_rate_pct: number;
  };
  latency_stats: {
    count: number;
    mean_ms: number;
    p50_ms: number;
    p95_ms: number;
    max_ms: number;
  };
  risk_distribution_recent: Record<string, number>;
  recent_predictions: Array<{
    prediction_id: string;
    timestamp: string;
    amount: number;
    time_sec: number;
    score: number;
    score_type: string;
    prediction: number;
    risk_category: string;
    model_id: string;
    latency_ms: number;
  }>;
  rolling_drift: DriftReport;
  latest_batch_drift: DriftReport | null;
  ground_truth_available: boolean;
  monitoring_note: string;
  ephemeral_note: string;
}

export interface AppSettingsResponse {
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
  active_model_id: string | null;
  effective_threshold: number;
  effective_threshold_mode: string;
  manual_threshold_override_active: boolean;
  live_cost_optimal_threshold: number | null;
  live_cost_optimal_value: number | null;
  cost_disclaimer: string;
}

export interface TrainJobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress_pct: number;
  message: string;
  logs: Array<{ ts: string; msg: string }>;
  result: {
    run_id: string;
    model_ids: string[];
    summaries: Array<{
      model_id: string;
      model_key: string;
      is_unsupervised: boolean;
      average_precision: number;
      pr_auc_trapezoid: number;
      roc_auc: number;
      f1: number;
    }>;
  } | null;
  error: string | null;
  elapsed_sec: number;
}
