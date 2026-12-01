import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fetchExperiment, type ExperimentDetail, type RunSummary } from "../api";

type SortKey = "run_id" | "algorithm" | "started_at" | "training_iteration_last";

export function ExperimentDetailPage() {
  const { experimentId } = useParams();
  const [item, setItem] = useState<ExperimentDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("started_at");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("desc");

  useEffect(() => {
    if (!experimentId) {
      return;
    }
    fetchExperiment(experimentId).then(setItem).catch((err) => setError(String(err)));
  }, [experimentId]);

  if (!experimentId) {
    return <p className="error-box">Missing experiment id.</p>;
  }

  const runs = Array.isArray(item?.runs) ? item.runs : [];

  function toggleSort(nextKey: SortKey) {
    if (sortKey === nextKey) {
      setSortDirection((current) => (current === "asc" ? "desc" : "asc"));
      return;
    }
    setSortKey(nextKey);
    setSortDirection(nextKey === "started_at" || nextKey === "training_iteration_last" ? "desc" : "asc");
  }

  const sortedRuns = useMemo(() => {
    const values = [...runs];
    values.sort((left: RunSummary, right: RunSummary) => {
      const compare = String(left[sortKey] ?? "").localeCompare(String(right[sortKey] ?? ""), undefined, { numeric: true });
      return sortDirection === "asc" ? compare : -compare;
    });
    return values;
  }, [runs, sortDirection, sortKey]);

  function sortLabel(key: SortKey, label: string) {
    if (sortKey !== key) {
      return label;
    }
    return `${label} ${sortDirection === "asc" ? "▲" : "▼"}`;
  }

  return (
    <section>
      <header className="page-header">
        <h2>{experimentId}</h2>
      </header>
      {error ? <p className="error-box">{error}</p> : null}
      {!item ? (
        <p>Loading experiment...</p>
      ) : (
        <>
          <article className="card">
            <p>Algorithms: {item.algorithms.join(", ") || "unknown"}</p>
            <p>Runs: {runs.length || item.run_ids.length}</p>
            {item.mlflow.available && item.mlflow.url ? (
              <a href={item.mlflow.url} target="_blank" rel="noreferrer">
                Open in MLflow
              </a>
            ) : null}
          </article>
          {runs.length > 0 ? (
            <table className="runs-table">
              <thead>
                <tr>
                  <th><button type="button" className="sort-header-button" onClick={() => toggleSort("run_id")}>{sortLabel("run_id", "Run")}</button></th>
                  <th><button type="button" className="sort-header-button" onClick={() => toggleSort("algorithm")}>{sortLabel("algorithm", "Algorithm")}</button></th>
                  <th><button type="button" className="sort-header-button" onClick={() => toggleSort("started_at")}>{sortLabel("started_at", "Date")}</button></th>
                  <th><button type="button" className="sort-header-button" onClick={() => toggleSort("training_iteration_last")}>{sortLabel("training_iteration_last", "Iterations")}</button></th>
                  <th>Report</th>
                  <th>Viewer</th>
                </tr>
              </thead>
              <tbody>
                {sortedRuns.map((run) => (
                  <tr key={run.run_id}>
                    <td>
                      <Link to={`/runs/${run.run_id}`}>{run.run_id}</Link>
                    </td>
                    <td>{run.algorithm ?? "unknown"}</td>
                    <td>{run.started_at ? new Date(run.started_at).toLocaleString() : "n/a"}</td>
                    <td>{run.training_iteration_last ?? "n/a"}</td>
                    <td>{run.report_available ? "yes" : "no"}</td>
                    <td>{run.viewer_available ? "yes" : "no"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <article className="card">
              <p className="muted">This backend response did not include expanded run rows.</p>
              <p className="muted">Restart the FastAPI backend to pick up the newer experiment-detail payload.</p>
              <div className="mini-list">
                {item.run_ids.map((runId) => (
                  <Link key={runId} to={`/runs/${runId}`} className="pill">
                    {runId}
                  </Link>
                ))}
              </div>
            </article>
          )}
        </>
      )}
    </section>
  );
}
