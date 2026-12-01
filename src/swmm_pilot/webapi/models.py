"""Pydantic models for the optional SWMM Pilot web API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Basic health payload."""

    status: str


class MlflowLink(BaseModel):
    """Resolved MLflow UI link information."""

    url: str | None
    available: bool


class ExperimentSummary(BaseModel):
    """Experiment-level summary for list views."""

    experiment_id: str
    run_count: int
    algorithms: list[str]
    latest_run_id: str | None
    latest_run_root: str | None
    mlflow: MlflowLink


class ExperimentDetail(BaseModel):
    """Expanded experiment view with discovered runs."""

    experiment_id: str
    run_ids: list[str]
    algorithms: list[str]
    runs: list["RunSummary"]
    mlflow: MlflowLink


class RunSummary(BaseModel):
    """Lightweight run card/table payload."""

    model_config = ConfigDict(populate_by_name=True)

    run_id: str
    experiment_id: str
    run_root: str
    algorithm: str | None
    framework: str | None
    started_at: str | None
    report_available: bool
    viewer_available: bool
    training_iteration_last: int | None
    reward_mode: str | None
    reward_scale: float | None
    mlflow: MlflowLink


class RunOverview(BaseModel):
    """Expanded run detail payload."""

    run_id: str
    experiment_id: str
    run_root: str
    algorithm: str | None
    framework: str | None
    started_at: str | None
    control_interval_sec: int | None
    reward_mode: str | None
    reward_scale: float | None
    reward_fn: str | None
    control_targets: list[str]
    action_settings: dict[str, object]
    model_hidden_layers: list[int]
    model_activation: str | None
    model_details: dict[str, object]
    training_iterations_target: int | None
    training_iteration_last: int | None
    training_details: dict[str, object]
    report_available: bool
    viewer_available: bool
    mlflow: MlflowLink


class ReportResponse(BaseModel):
    """Generated report payload."""

    report_path: str | None
    report_markdown: str | None
    asset_base_url: str | None
    available: bool


class EventArtifactSummary(BaseModel):
    """One event artifact summary."""

    event_id: str
    csv_path: str
    phase: str


class ViewerArtifactSummary(BaseModel):
    """One viewer-launchable artifact group."""

    artifact_id: str
    phase: str
    episode_base_path: str
    inp_path: str | None
    out_path: str | None
    csv_path: str | None


class SeriesPoint(BaseModel):
    """One time/value point for web plots."""

    swmm_time: str
    value: float
    precip_mmph: float | None = None


class EventSeriesResponse(BaseModel):
    """Dynamic event comparison series for selected runs."""

    event_id: str
    metric: str
    runs: list[str]
    labels: list[str]
    final_values: dict[str, float]
    series_by_run: dict[str, list[SeriesPoint]]


class ViewerArtifactDetail(BaseModel):
    """CSV-backed detail for one viewer artifact."""

    artifact: ViewerArtifactSummary
    columns: list[str]
    rows: list[dict[str, str]]


class PickedPathResponse(BaseModel):
    """One local file-picker result."""

    path: str | None


class ViewerNode(BaseModel):
    """One rendered node in the web viewer."""

    node_id: str
    x: float
    y: float
    is_storage: bool
    is_outfall: bool
    reported: bool


class ViewerLink(BaseModel):
    """One rendered link polyline in the web viewer."""

    link_id: str
    from_node: str | None
    to_node: str | None
    points: list[list[float]]
    reported: bool


class ViewerSeries(BaseModel):
    """One labeled viewer timeseries."""

    label: str
    values: list[float]


class ViewerControlTarget(BaseModel):
    """One control-target series plus mapped link."""

    label: str
    link_id: str
    values: list[float]


class ViewerWebPayload(BaseModel):
    """Web-native payload derived from the actual desktop viewer data layer."""

    artifact: ViewerArtifactSummary
    data_available: bool = True
    warning_message: str | None = None
    mode: str
    pollutant: str | None
    available_modes: list[str]
    available_pollutants: list[str]
    times: list[str]
    map_label: str
    total_title: str
    total_ylabel: str
    node_title: str
    node_ylabel: str
    link_title: str
    link_ylabel: str
    nodes: list[ViewerNode]
    links: list[ViewerLink]
    selected_node_ids: list[str]
    selected_link_ids: list[str]
    node_map_series: dict[str, list[float]]
    flood_map_series: dict[str, list[float]]
    outfall_series: dict[str, list[float]]
    link_series: dict[str, list[float]]
    total_series: list[float]
    precip_series: list[float]
    node_panel_series: list[ViewerSeries]
    link_panel_series: list[ViewerSeries]
    control_targets: list[ViewerControlTarget]


class RunComparisonRequest(BaseModel):
    """Requested run ids for a comparison view."""

    run_ids: list[str]


class RunComparisonEntry(BaseModel):
    """One run payload inside a comparison response."""

    run: RunOverview
    events: list[EventArtifactSummary]
    viewer_artifacts: list[ViewerArtifactSummary]


class RunComparisonResponse(BaseModel):
    """Multi-run comparison payload."""

    run_ids: list[str]
    shared_event_ids: list[str]
    compared_runs: list[RunComparisonEntry]
