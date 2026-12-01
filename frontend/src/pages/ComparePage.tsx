import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { compareRuns, fetchEventSeries, type EventSeriesResponse, type RunComparisonResponse } from "../api";
import { SimpleBarChart, SimpleLineChart, type IndexWindow } from "../components/SimpleCharts";

const COLORS = ["#000000", "#1f77b4", "#2d8f4e", "#f28c28", "#8b5cf6"];
const EVENT_TIMESTAMP_PATTERN = /(\d{8}_\d{4})/i;

function normalizeEventId(eventId: string): string {
  const match = EVENT_TIMESTAMP_PATTERN.exec(eventId);
  return match ? match[1].toLowerCase() : eventId.toLowerCase();
}

export function ComparePage() {
  const [searchParams] = useSearchParams();
  const [comparison, setComparison] = useState<RunComparisonResponse | null>(null);
  const [eventSeries, setEventSeries] = useState<EventSeriesResponse | null>(null);
  const [timeWindow, setTimeWindow] = useState<IndexWindow | null>(null);
  const [error, setError] = useState<string | null>(null);
  const runIds = searchParams.getAll("run");
  const runIdsKey = runIds.join("|");
  const [selectedEventId, setSelectedEventId] = useState<string>("");
  const normalizedSharedEventIds = useMemo(
    () => Array.from(new Set((comparison?.shared_event_ids ?? []).map((eventId) => normalizeEventId(eventId)))).sort(),
    [comparison],
  );
  const eventIdCandidatesByNormalized = useMemo(() => {
    const mapping = new Map<string, string[]>();
    for (const run of comparison?.compared_runs ?? []) {
      for (const event of run.events) {
        if (event.phase !== "eval") {
          continue;
        }
        const normalized = normalizeEventId(event.event_id);
        const existing = mapping.get(normalized) ?? [];
        if (!existing.includes(event.event_id)) {
          existing.push(event.event_id);
        }
        mapping.set(normalized, existing);
      }
    }
    return mapping;
  }, [comparison]);

  useEffect(() => {
    if (runIds.length === 0) {
      setComparison(null);
      setError(null);
      setSelectedEventId("");
      return;
    }
    setComparison(null);
    setEventSeries(null);
    setTimeWindow(null);
    setError(null);
    compareRuns(runIds).then((payload) => {
      setComparison(payload);
      setSelectedEventId(normalizeEventId(payload.shared_event_ids[0] ?? ""));
    }).catch((err) => setError(String(err)));
  }, [runIdsKey]);

  useEffect(() => {
    if (!selectedEventId || runIds.length === 0) {
      setEventSeries(null);
      return;
    }
    setEventSeries(null);
    setTimeWindow(null);
    setError(null);
    const normalized = normalizeEventId(selectedEventId);
    const candidateIds = [normalized, ...(eventIdCandidatesByNormalized.get(normalized) ?? [])].filter(
      (value, index, array) => array.indexOf(value) === index,
    );
    let active = true;

    async function loadSeries() {
      let lastError: unknown = null;
      for (const candidateId of candidateIds) {
        try {
          const payload = await fetchEventSeries(candidateId, runIds);
          if (active) {
            setEventSeries(payload);
          }
          return;
        } catch (err) {
          lastError = err;
        }
      }
      if (active) {
        setError(String(lastError));
      }
    }

    void loadSeries();
    return () => {
      active = false;
    };
  }, [eventIdCandidatesByNormalized, runIdsKey, selectedEventId]);

  useEffect(() => {
    if (normalizedSharedEventIds.length === 0) {
      return;
    }
    if (!normalizedSharedEventIds.includes(selectedEventId)) {
      setSelectedEventId(normalizedSharedEventIds[0]);
    }
  }, [normalizedSharedEventIds, selectedEventId]);

  const lineSeries = useMemo(() => {
    if (!eventSeries) {
      return [];
    }
    return eventSeries.labels.map((label, index) => ({
      label,
      color: COLORS[index % COLORS.length],
      points: eventSeries.series_by_run[label]?.map((point) => point.value) ?? [],
    }));
  }, [eventSeries]);

  const barItems = useMemo(() => {
    if (!eventSeries) {
      return [];
    }
    return eventSeries.labels.map((label, index) => ({
      label,
      value: eventSeries.final_values[label] ?? 0,
      color: COLORS[index % COLORS.length],
    }));
  }, [eventSeries]);

  return (
    <section>
      <header className="page-header">
        <h2>Run Comparison</h2>
      </header>
      {error ? <p className="error-box">{error}</p> : null}
      {runIds.length === 0 ? (
        <p className="muted">
          No runs selected. Go to <Link to="/runs">Runs</Link> and choose at least one run.
        </p>
      ) : !comparison ? (
        <p>Loading comparison...</p>
      ) : (
        <>
          <div className="grid-cards">
            {comparison.compared_runs.map((entry, index) => (
              <article key={entry.run.run_id} className="card">
                <h3>
                  <Link to={`/runs/${entry.run.run_id}`}>{entry.run.run_id}</Link>
                </h3>
                <p>{entry.run.algorithm ?? "unknown"} | {entry.run.framework ?? "unknown framework"}</p>
                <p>Experiment: {entry.run.experiment_id}</p>
                <p>Iterations: {entry.run.training_iteration_last ?? "n/a"} / {entry.run.training_iterations_target ?? "n/a"}</p>
                <p>Series color: <span className="color-chip" style={{ backgroundColor: COLORS[index % COLORS.length] }} /></p>
              </article>
            ))}
          </div>
          <div className="filter-row">
            <label>
              Event
              <select
                value={selectedEventId}
                onChange={(event) => setSelectedEventId(event.target.value)}
                disabled={normalizedSharedEventIds.length === 0}
              >
                {normalizedSharedEventIds.map((eventId) => (
                  <option key={eventId} value={eventId}>
                    {eventId}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {normalizedSharedEventIds.length === 0 ? (
            <p className="muted">No common eval event ids found across the selected runs.</p>
          ) : null}
          {eventSeries ? (
            <>
              <article className="card">
                <h3>Event Series</h3>
                <p>{eventSeries.event_id}</p>
                <SimpleLineChart series={lineSeries} height={260} xWindow={timeWindow} onWindowChange={setTimeWindow} />
              </article>
              <article className="card">
                <h3>Final {eventSeries.metric}</h3>
                <SimpleBarChart items={barItems} height={220} />
              </article>
            </>
          ) : normalizedSharedEventIds.length > 0 ? (
            <p className="muted">No shared event selected yet.</p>
          ) : null}
        </>
      )}
    </section>
  );
}
