export type MlflowLink = {
  url: string | null;
  available: boolean;
};

export type ExperimentSummary = {
  experiment_id: string;
  run_count: number;
  algorithms: string[];
  latest_run_id: string | null;
  latest_run_root: string | null;
  mlflow: MlflowLink;
};

export type RunSummary = {
  run_id: string;
  experiment_id: string;
  run_root: string;
  algorithm: string | null;
  framework: string | null;
  started_at: string | null;
  report_available: boolean;
  viewer_available: boolean;
  training_iteration_last: number | null;
  reward_mode: string | null;
  reward_scale: number | null;
  mlflow: MlflowLink;
};

export type ExperimentDetail = {
  experiment_id: string;
  run_ids: string[];
  algorithms: string[];
  runs: RunSummary[];
  mlflow: MlflowLink;
};

export type RunOverview = {
  run_id: string;
  experiment_id: string;
  run_root: string;
  algorithm: string | null;
  framework: string | null;
  started_at: string | null;
  control_interval_sec: number | null;
  reward_mode: string | null;
  reward_scale: number | null;
  reward_fn: string | null;
  control_targets: string[];
  action_settings: Record<string, unknown>;
  model_hidden_layers: number[];
  model_activation: string | null;
  model_details: Record<string, unknown>;
  training_iterations_target: number | null;
  training_iteration_last: number | null;
  training_details: Record<string, unknown>;
  report_available: boolean;
  viewer_available: boolean;
  mlflow: MlflowLink;
};

export type ReportResponse = {
  report_path: string | null;
  report_markdown: string | null;
  asset_base_url: string | null;
  available: boolean;
};

export type EventArtifactSummary = {
  event_id: string;
  csv_path: string;
  phase: string;
};

export type ViewerArtifactSummary = {
  artifact_id: string;
  phase: string;
  episode_base_path: string;
  inp_path: string | null;
  out_path: string | null;
  csv_path: string | null;
};

export type ViewerArtifactDetail = {
  artifact: ViewerArtifactSummary;
  columns: string[];
  rows: Record<string, string>[];
};

export type PickedPathResponse = {
  path: string | null;
};

export type ViewerNode = {
  node_id: string;
  x: number;
  y: number;
  is_storage: boolean;
  is_outfall: boolean;
  reported: boolean;
};

export type ViewerLink = {
  link_id: string;
  from_node: string | null;
  to_node: string | null;
  points: number[][];
  reported: boolean;
};

export type ViewerSeries = {
  label: string;
  values: number[];
};

export type ViewerControlTarget = {
  label: string;
  link_id: string;
  values: number[];
};

export type ViewerWebPayload = {
  artifact: ViewerArtifactSummary;
  data_available: boolean;
  warning_message: string | null;
  mode: string;
  pollutant: string | null;
  available_modes: string[];
  available_pollutants: string[];
  times: string[];
  map_label: string;
  total_title: string;
  total_ylabel: string;
  node_title: string;
  node_ylabel: string;
  link_title: string;
  link_ylabel: string;
  nodes: ViewerNode[];
  links: ViewerLink[];
  selected_node_ids: string[];
  selected_link_ids: string[];
  node_map_series: Record<string, number[]>;
  flood_map_series: Record<string, number[]>;
  outfall_series: Record<string, number[]>;
  link_series: Record<string, number[]>;
  total_series: number[];
  precip_series: number[];
  node_panel_series: ViewerSeries[];
  link_panel_series: ViewerSeries[];
  control_targets: ViewerControlTarget[];
};

export type SeriesPoint = {
  swmm_time: string;
  value: number;
  precip_mmph: number | null;
};

export type EventSeriesResponse = {
  event_id: string;
  metric: string;
  runs: string[];
  labels: string[];
  final_values: Record<string, number>;
  series_by_run: Record<string, SeriesPoint[]>;
};

export type RunComparisonEntry = {
  run: RunOverview;
  events: EventArtifactSummary[];
  viewer_artifacts: ViewerArtifactSummary[];
};

export type RunComparisonResponse = {
  run_ids: string[];
  shared_event_ids: string[];
  compared_runs: RunComparisonEntry[];
};

const RAW_API_BASE = import.meta.env.VITE_SWMM_PILOT_API_BASE ?? "";
export const API_BASE = RAW_API_BASE.replace(/\/+$/, "");

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) {
    const body = await response.text();
    if (body.trimStart().toLowerCase().startsWith("<!doctype") || body.trimStart().startsWith("<")) {
      throw new Error(`API route returned HTML instead of JSON for ${path}. Restart the web API/backend and try again.`);
    }
    throw new Error(`Unexpected response type for ${path}: ${contentType || "unknown"}`);
  }
  return response.json() as Promise<T>;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export function fetchExperiments() {
  return getJson<ExperimentSummary[]>("/api/experiments");
}

export function fetchExperiment(experimentId: string) {
  return getJson<ExperimentDetail>(`/api/experiments/${experimentId}`);
}

export function fetchRuns() {
  return getJson<RunSummary[]>("/api/runs");
}

export function fetchRun(runId: string) {
  return getJson<RunOverview>(`/api/runs/${runId}`);
}

export function fetchRunReport(runId: string) {
  return getJson<ReportResponse>(`/api/runs/${runId}/report`);
}

export function fetchRunEvents(runId: string) {
  return getJson<EventArtifactSummary[]>(`/api/runs/${runId}/events`);
}

export function fetchViewerArtifacts(runId: string) {
  return getJson<ViewerArtifactSummary[]>(`/api/runs/${runId}/viewer`);
}

export function fetchViewerArtifactDetail(runId: string, artifactId: string) {
  return getJson<ViewerArtifactDetail>(`/api/runs/${runId}/viewer/detail?artifact_id=${encodeURIComponent(artifactId)}`);
}

export function pickViewerFile(kind: "inp" | "out" | "csv") {
  return getJson<PickedPathResponse>(`/api/viewer/pick-file?kind=${encodeURIComponent(kind)}`);
}

export function fetchViewerPayload(
  runId: string,
  artifactId: string,
  mode: string,
  pollutant?: string | null,
  nodeIds: string[] = [],
  linkIds: string[] = [],
  options?: { nodeSelectionExplicit?: boolean; linkSelectionExplicit?: boolean },
) {
  const params = new URLSearchParams();
  params.set("artifact_id", artifactId);
  params.set("mode", mode);
  if (pollutant) {
    params.set("pollutant", pollutant);
  }
  if (options?.nodeSelectionExplicit && nodeIds.length === 0) {
    params.set("node_selection", "empty");
  }
  if (options?.linkSelectionExplicit && linkIds.length === 0) {
    params.set("link_selection", "empty");
  }
  for (const item of nodeIds) {
    params.append("node_id", item);
  }
  for (const item of linkIds) {
    params.append("link_id", item);
  }
  return getJson<ViewerWebPayload>(`/api/runs/${runId}/viewer/payload?${params.toString()}`);
}

export function fetchCustomViewerPayload(
  inpPath: string,
  outPath: string,
  csvPath?: string | null,
  mode: string = "hydraulics",
  pollutant?: string | null,
  nodeIds: string[] = [],
  linkIds: string[] = [],
  options?: { nodeSelectionExplicit?: boolean; linkSelectionExplicit?: boolean },
) {
  const params = new URLSearchParams();
  params.set("inp_path", inpPath);
  params.set("out_path", outPath);
  params.set("mode", mode);
  if (csvPath) {
    params.set("csv_path", csvPath);
  }
  if (pollutant) {
    params.set("pollutant", pollutant);
  }
  if (options?.nodeSelectionExplicit && nodeIds.length === 0) {
    params.set("node_selection", "empty");
  }
  if (options?.linkSelectionExplicit && linkIds.length === 0) {
    params.set("link_selection", "empty");
  }
  for (const item of nodeIds) {
    params.append("node_id", item);
  }
  for (const item of linkIds) {
    params.append("link_id", item);
  }
  return getJson<ViewerWebPayload>(`/api/viewer/custom/payload?${params.toString()}`);
}

export function compareRuns(runIds: string[]) {
  return postJson<RunComparisonResponse>("/api/comparisons/runs", { run_ids: runIds });
}

export function fetchEventSeries(eventId: string, runIds: string[], metric: string = "total_flood_vol") {
  const params = new URLSearchParams();
  for (const runId of runIds) {
    params.append("run_id", runId);
  }
  params.set("metric", metric);
  return getJson<EventSeriesResponse>(`/api/comparisons/events/${encodeURIComponent(eventId)}?${params.toString()}`);
}
