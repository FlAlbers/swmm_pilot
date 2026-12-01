import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { fetchExperiments, type ExperimentSummary } from "../api";

type SortKey = "experiment_id" | "run_count" | "latest_run_id";

export function ExperimentsPage() {
  const [items, setItems] = useState<ExperimentSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("experiment_id");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("asc");

  useEffect(() => {
    fetchExperiments().then(setItems).catch((err) => setError(String(err)));
  }, []);

  function toggleSort(nextKey: SortKey) {
    if (sortKey === nextKey) {
      setSortDirection((current) => (current === "asc" ? "desc" : "asc"));
      return;
    }
    setSortKey(nextKey);
    setSortDirection(nextKey === "run_count" ? "desc" : "asc");
  }

  const sortedItems = useMemo(() => {
    const values = [...items];
    values.sort((left, right) => {
      const leftValue = String(left[sortKey] ?? "");
      const rightValue = String(right[sortKey] ?? "");
      const compare = leftValue.localeCompare(rightValue, undefined, { numeric: true });
      return sortDirection === "asc" ? compare : -compare;
    });
    return values;
  }, [items, sortDirection, sortKey]);

  function sortLabel(key: SortKey, label: string) {
    if (sortKey !== key) {
      return label;
    }
    return `${label} ${sortDirection === "asc" ? "▲" : "▼"}`;
  }

  return (
    <section>
      <header className="page-header">
        <h2>Experiments</h2>
      </header>
      {error ? <p className="error-box">{error}</p> : null}
      <table className="runs-table">
        <thead>
          <tr>
            <th>
              <button type="button" className="sort-header-button" onClick={() => toggleSort("experiment_id")}>
                {sortLabel("experiment_id", "Experiment")}
              </button>
            </th>
            <th>
              <button type="button" className="sort-header-button" onClick={() => toggleSort("run_count")}>
                {sortLabel("run_count", "Runs")}
              </button>
            </th>
            <th>Algorithms</th>
            <th>
              <button type="button" className="sort-header-button" onClick={() => toggleSort("latest_run_id")}>
                {sortLabel("latest_run_id", "Latest run")}
              </button>
            </th>
            <th>MLflow</th>
          </tr>
        </thead>
        <tbody>
          {sortedItems.map((item) => (
            <tr key={item.experiment_id}>
              <td>
                <Link to={`/experiments/${item.experiment_id}`}>{item.experiment_id}</Link>
              </td>
              <td>{item.run_count}</td>
              <td>{item.algorithms.join(", ") || "unknown"}</td>
              <td>{item.latest_run_id ?? "n/a"}</td>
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
