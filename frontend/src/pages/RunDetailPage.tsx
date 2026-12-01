import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import { Link, useParams } from "react-router-dom";
import { fetchRun, fetchRunReport, type ReportResponse, type RunOverview } from "../api";

export function RunDetailPage() {
  const { runId } = useParams();
  const [item, setItem] = useState<RunOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"overview" | "report">("overview");
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId) {
      return;
    }
    setItem(null);
    setError(null);
    setReport(null);
    setReportError(null);
    setActiveTab("overview");
    fetchRun(runId).then(setItem).catch((err) => setError(String(err)));
  }, [runId]);

  useEffect(() => {
    if (!runId || activeTab !== "report" || report !== null) {
      return;
    }
    fetchRunReport(runId).then(setReport).catch((err) => setReportError(String(err)));
  }, [activeTab, report, runId]);

  if (!runId) {
    return <p className="error-box">Missing run id.</p>;
  }
  if (error) {
    return <p className="error-box">{error}</p>;
  }
  if (!item) {
    return <p>Loading run overview...</p>;
  }

  function resolveReportAssetUrl(rawUrl: string | null | undefined): string {
    if (!rawUrl || !report?.asset_base_url) {
      return rawUrl ?? "";
    }
    if (/^(https?:|mailto:|#)/.test(rawUrl)) {
      return rawUrl;
    }
    return `${import.meta.env.VITE_SWMM_PILOT_API_BASE ?? "http://127.0.0.1:8000"}${report.asset_base_url}/${rawUrl}`;
  }

  return (
    <section>
      <header className="page-header">
        <h2>{item.run_id}</h2>
        <p>{item.algorithm ?? "unknown"} | {item.framework ?? "unknown framework"}</p>
        <div className="tab-row">
          <button className={activeTab === "overview" ? "tab-button active" : "tab-button"} onClick={() => setActiveTab("overview")}>
            Overview
          </button>
          <button className={activeTab === "report" ? "tab-button active" : "tab-button"} onClick={() => setActiveTab("report")}>
            Report
          </button>
          <Link className="tab-link" to={`/runs/${item.run_id}/viewer`}>
            Viewer
          </Link>
        </div>
      </header>
      {activeTab === "overview" ? (
        <div className="grid-cards">
          <article className="card">
            <h3>Run Overview</h3>
            <p>Experiment: {item.experiment_id}</p>
            <p>Control interval: {item.control_interval_sec ?? "n/a"} s</p>
            <p>Reward mode: {item.reward_mode ?? "n/a"}</p>
            <p>Reward scale: {item.reward_scale ?? "n/a"}</p>
            <p>Iterations: {item.training_iteration_last ?? "n/a"} / {item.training_iterations_target ?? "n/a"}</p>
          </article>
          <article className="card">
            <h3>Model</h3>
            <p>Hidden layers: {item.model_hidden_layers.join(" x ") || "n/a"}</p>
            <p>Activation: {item.model_activation ?? "n/a"}</p>
            <p>Control targets: {item.control_targets.length}</p>
            <p>Report: {item.report_available ? "available" : "missing"}</p>
            <p>Viewer: {item.viewer_available ? "available" : "missing"}</p>
          </article>
          <article className="card">
            <h3>Links</h3>
            <p className="path-block">{item.run_root}</p>
            {item.mlflow.available && item.mlflow.url ? (
              <a href={item.mlflow.url} target="_blank" rel="noreferrer">
                Open in MLflow
              </a>
            ) : (
              <span className="muted">MLflow link unavailable</span>
            )}
          </article>
        </div>
      ) : (
        <article className="card markdown-card">
          <h3>Run Report</h3>
          {reportError ? <p className="error-box">{reportError}</p> : null}
          {!report ? (
            <p>Loading report...</p>
          ) : report.available && report.report_markdown ? (
            <div className="markdown-body">
              <ReactMarkdown
                components={{
                  a: ({ href, ...props }) => <a {...props} href={resolveReportAssetUrl(href)} target="_blank" rel="noreferrer" />,
                  img: ({ src, alt, ...props }) => <img {...props} src={resolveReportAssetUrl(src)} alt={alt ?? ""} />,
                }}
              >
                {report.report_markdown}
              </ReactMarkdown>
            </div>
          ) : (
            <p className="muted">No generated report found for this run.</p>
          )}
        </article>
      )}
    </section>
  );
}
