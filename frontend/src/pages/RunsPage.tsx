import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { fetchRuns, type RunSummary } from "../api";

type SortKey = "started_at" | "experiment_id" | "run_id" | "algorithm" | "training_iteration_last" | "report_available" | "viewer_available";

export function RunsPage() {
  const [items, setItems] = useState<RunSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const [experimentFilter, setExperimentFilter] = useState<string[]>([]);
  const [experimentFilterOpen, setExperimentFilterOpen] = useState(false);
  const [textFilter, setTextFilter] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("started_at");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("desc");

  useEffect(() => {
    fetchRuns().then(setItems).catch((err) => setError(String(err)));
  }, []);

  function toggleRun(runId: string) {
    setSelectedRunIds((current) =>
      current.includes(runId) ? current.filter((value) => value !== runId) : [...current, runId],
    );
  }

  const compareHref =
    selectedRunIds.length > 0
      ? `/compare?${selectedRunIds.map((runId) => `run=${encodeURIComponent(runId)}`).join("&")}`
      : null;

  const experimentOptions = useMemo(
    () => Array.from(new Set(items.map((item) => item.experiment_id))).sort(),
    [items],
  );

  function toggleExperimentFilter(experimentId: string) {
    setExperimentFilter((current) =>
      current.includes(experimentId)
        ? current.filter((item) => item !== experimentId)
        : [...current, experimentId],
    );
  }

  function toggleSort(nextKey: SortKey) {
    if (sortKey === nextKey) {
      setSortDirection((current) => (current === "asc" ? "desc" : "asc"));
      return;
    }
    setSortKey(nextKey);
    setSortDirection(nextKey === "started_at" || nextKey === "training_iteration_last" ? "desc" : "asc");
  }

  function sortLabel(key: SortKey, label: string) {
    if (sortKey !== key) {
      return label;
    }
    return `${label} ${sortDirection === "asc" ? "▲" : "▼"}`;
  }

  const filteredItems = useMemo(() => {
    const filtered = items.filter((item) => {
      const text = `${item.run_id} ${item.experiment_id} ${item.algorithm ?? ""}`.toLowerCase();
      if (experimentFilter.length > 0 && !experimentFilter.includes(item.experiment_id)) {
        return false;
      }
      if (textFilter && !text.includes(textFilter.toLowerCase())) {
        return false;
      }
      return true;
    });
    filtered.sort((left, right) => {
      const leftValue = (left[sortKey] ?? "") as string | number;
      const rightValue = (right[sortKey] ?? "") as string | number;
      const compare = String(leftValue).localeCompare(String(rightValue), undefined, { numeric: true });
      return sortDirection === "asc" ? compare : -compare;
    });
    return filtered;
  }, [experimentFilter, items, sortDirection, sortKey, textFilter]);

  return (
    <section>
      <header className="page-header">
        <h2>Runs</h2>
      </header>
      {error ? <p className="error-box">{error}</p> : null}
      <div className="filter-row">
        <div className="filter-dropdown">
          <span className="filter-label">Experiment</span>
          <button
            type="button"
            className="filter-dropdown-button"
            onClick={() => setExperimentFilterOpen((current) => !current)}
          >
            {experimentFilter.length > 0 ? `${experimentFilter.length} selected` : "All"}
          </button>
          {experimentFilterOpen ? (
            <div className="filter-dropdown-menu">
              <label className="filter-checkbox-row">
                <input
                  type="checkbox"
                  checked={experimentFilter.length === 0}
                  onChange={() => setExperimentFilter([])}
                />
                All experiments
              </label>
              {experimentOptions.map((value) => (
                <label key={value} className="filter-checkbox-row">
                  <input
                    type="checkbox"
                    checked={experimentFilter.includes(value)}
                    onChange={() => toggleExperimentFilter(value)}
                  />
                  {value}
                </label>
              ))}
            </div>
          ) : null}
        </div>
        <label>
          Search
          <input type="text" value={textFilter} onChange={(event) => setTextFilter(event.target.value)} placeholder="run id, experiment, algo" />
        </label>
        {compareHref ? (
          <Link to={compareHref} className="tab-link">
            Compare selected runs
          </Link>
        ) : (
          <span className="tab-link disabled-link">Compare selected runs</span>
        )}
      </div>
      <table className="runs-table">
        <thead>
          <tr>
            <th>Compare</th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("run_id")}>{sortLabel("run_id", "Run")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("experiment_id")}>{sortLabel("experiment_id", "Experiment")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("algorithm")}>{sortLabel("algorithm", "Algorithm")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("started_at")}>{sortLabel("started_at", "Date")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("training_iteration_last")}>{sortLabel("training_iteration_last", "Iter")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("report_available")}>{sortLabel("report_available", "Report")}</button></th>
            <th><button type="button" className="sort-header-button" onClick={() => toggleSort("viewer_available")}>{sortLabel("viewer_available", "Viewer")}</button></th>
            <th>MLflow</th>
          </tr>
        </thead>
        <tbody>
          {filteredItems.map((item) => (
            <tr key={item.run_id}>
              <td>
                <input
                  type="checkbox"
                  aria-label={`Select ${item.run_id} for comparison`}
                  checked={selectedRunIds.includes(item.run_id)}
                  onChange={() => toggleRun(item.run_id)}
                />
              </td>
              <td>
                <Link to={`/runs/${item.run_id}`}>{item.run_id}</Link>
              </td>
              <td>
                <Link to={`/experiments/${item.experiment_id}`}>{item.experiment_id}</Link>
              </td>
              <td>{item.algorithm ?? "unknown"}</td>
              <td>{item.started_at ? new Date(item.started_at).toLocaleString() : "n/a"}</td>
              <td>{item.training_iteration_last ?? "n/a"}</td>
              <td>{item.report_available ? "yes" : "no"}</td>
              <td>{item.viewer_available ? "yes" : "no"}</td>
              <td>
                {item.mlflow.available && item.mlflow.url ? (
                  <a href={item.mlflow.url} target="_blank" rel="noreferrer">
                    Open
                  </a>
                ) : (
                  "n/a"
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
