import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { fetchCustomViewerPayload, fetchViewerArtifacts, fetchViewerPayload, type ViewerArtifactSummary, type ViewerLink, type ViewerNode, type ViewerWebPayload } from "../api";
import { SimpleLineChart, type IndexWindow, type LineSeries } from "../components/SimpleCharts";

const NODE_COLORS = ["#1f77b4", "#2d8f4e", "#f28c28", "#8b5cf6", "#db2777", "#0891b2"];
const LINK_COLORS = ["#7c3aed", "#db2777", "#0891b2", "#ca8a04", "#15803d", "#0f766e"];
const CONTROL_COLORS = ["#15803d", "#0f766e", "#1d4ed8", "#b45309", "#7c3aed", "#be185d"];
const VIEWBOX_WIDTH = 980;
const VIEWBOX_HEIGHT = 460;
const MAP_LEFT = 44;
const MAP_RIGHT = 44;
const MAP_TOP = 56;
const MAP_BOTTOM = 56;
const MIN_ZOOM_RATIO = 0.04;
const MAX_ZOOM_RATIO = 8;
const MIN_SYMBOL_SCALE = 0.08;
const MAX_SYMBOL_SCALE = 6;

type RectState = {
  startX: number;
  startY: number;
  endX: number;
  endY: number;
  additive: boolean;
};

type ViewBoxState = {
  x: number;
  y: number;
  width: number;
  height: number;
};

type TimelineLayout = {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
};

const DEFAULT_VIEW_BOX: ViewBoxState = {
  x: 0,
  y: 0,
  width: VIEWBOX_WIDTH,
  height: VIEWBOX_HEIGHT,
};

function normalizeCoordinates(payload: ViewerWebPayload) {
  const xs = payload.nodes.map((item) => item.x);
  const ys = payload.nodes.map((item) => item.y);
  if (xs.length === 0 || ys.length === 0) {
    return { minX: 0, minY: 0, width: 1, height: 1 };
  }
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = maxX - minX || 1;
  const height = maxY - minY || 1;
  return { minX, minY, width, height };
}

function clamp(value: number, lower: number, upper: number) {
  return Math.min(Math.max(value, lower), upper);
}

function toggleId(current: string[], value: string) {
  return current.includes(value) ? current.filter((item) => item !== value) : [...current, value];
}

function polylineMidpoint(points: number[][]) {
  if (points.length === 0) {
    return [0, 0];
  }
  if (points.length === 1) {
    return points[0];
  }
  let total = 0;
  const lengths: number[] = [];
  for (let index = 0; index < points.length - 1; index += 1) {
    const dx = points[index + 1][0] - points[index][0];
    const dy = points[index + 1][1] - points[index][1];
    const length = Math.hypot(dx, dy);
    lengths.push(length);
    total += length;
  }
  if (total <= 0) {
    return points[Math.floor(points.length / 2)];
  }
  const target = total / 2;
  let walked = 0;
  for (let index = 0; index < lengths.length; index += 1) {
    const length = lengths[index];
    if (walked + length >= target && length > 0) {
      const frac = (target - walked) / length;
      return [
        points[index][0] + (points[index + 1][0] - points[index][0]) * frac,
        points[index][1] + (points[index + 1][1] - points[index][1]) * frac,
      ];
    }
    walked += length;
  }
  return points[points.length - 1];
}

function artifactLabel(item: ViewerArtifactSummary) {
  const prefix = `${item.phase}/`;
  return item.artifact_id.startsWith(prefix) ? item.artifact_id : `${item.phase}/${item.artifact_id}`;
}

function legendRangeValues(values: number[], options?: { absolute?: boolean }) {
  const absolute = options?.absolute ?? false;
  const prepared = values
    .map((value) => (absolute ? Math.abs(value) : value))
    .filter((value) => Number.isFinite(value));
  if (prepared.length === 0) {
    return [0, 0, 0];
  }
  const min = Math.min(...prepared);
  const max = Math.max(...prepared);
  const mid = (min + max) / 2;
  return [min, mid, max];
}

function valueColor(value: number, min: number, max: number) {
  const normalized = max > min ? (value - min) / (max - min) : 0.5;
  const t = clamp(normalized, 0, 1);
  const r = Math.round(68 + t * 178);
  const g = Math.round(33 + t * 200);
  const b = Math.round(84 + (1 - t) * 120);
  return `rgb(${r}, ${g}, ${b})`;
}

function timelineIndexFromClientX(clientX: number, rect: DOMRect, layout: TimelineLayout, count: number) {
  const innerWidth = layout.width - layout.left - layout.right;
  const px = ((clientX - rect.left) / rect.width) * layout.width;
  const normalized = clamp((px - layout.left) / Math.max(innerWidth, 1), 0, 1);
  return Math.round(normalized * Math.max(count - 1, 0));
}

function extractUnit(label: string | null | undefined) {
  if (!label) {
    return "";
  }
  const parts = label.trim().split(/\s+/);
  return parts.length > 1 ? parts[parts.length - 1] : "";
}

function formatDisplayText(value: string | null | undefined) {
  if (!value) {
    return "";
  }
  return value.split("m^3/s").join("m³/s");
}

const TIME_SLIDER_HEADER_FORMATTER = new Intl.DateTimeFormat(undefined, {
  year: "numeric",
  month: "short",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
});

const TIME_SLIDER_TICK_FORMATTER = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
});

function formatTimeSliderHeader(value: string | null | undefined) {
  if (!value) {
    return "n/a";
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return TIME_SLIDER_HEADER_FORMATTER.format(parsed);
}

function formatTimeSliderTick(value: string | null | undefined) {
  if (!value) {
    return "n/a";
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return TIME_SLIDER_TICK_FORMATTER.format(parsed);
}

function buildTimeSliderTickIndexes(count: number) {
  if (count <= 0) {
    return [];
  }
  if (count === 1) {
    return [0];
  }
  return Array.from(
    new Set([0, Math.round((count - 1) * 0.33), Math.round((count - 1) * 0.66), count - 1]),
  ).sort((left, right) => left - right);
}

export function ViewerPage() {
  const { runId } = useParams();
  const [searchParams] = useSearchParams();
  const [artifacts, setArtifacts] = useState<ViewerArtifactSummary[]>([]);
  const [selectedArtifactId, setSelectedArtifactId] = useState("");
  const [mode, setMode] = useState("hydraulics");
  const [pollutant, setPollutant] = useState("");
  const [payload, setPayload] = useState<ViewerWebPayload | null>(null);
  const [timeIndex, setTimeIndex] = useState(0);
  const [selectedNodeIds, setSelectedNodeIds] = useState<string[]>([]);
  const [selectedLinkIds, setSelectedLinkIds] = useState<string[]>([]);
  const [nodeSelectionExplicit, setNodeSelectionExplicit] = useState(false);
  const [linkSelectionExplicit, setLinkSelectionExplicit] = useState(false);
  const [selectionOpen, setSelectionOpen] = useState(false);
  const [nodeSearch, setNodeSearch] = useState("");
  const [linkSearch, setLinkSearch] = useState("");
  const [dragRect, setDragRect] = useState<RectState | null>(null);
  const [viewBox, setViewBox] = useState<ViewBoxState>(DEFAULT_VIEW_BOX);
  const [timeWindow, setTimeWindow] = useState<IndexWindow | null>(null);
  const [timelineDragging, setTimelineDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const selectedNodeKey = selectedNodeIds.join("|");
  const selectedLinkKey = selectedLinkIds.join("|");
  const svgRef = useRef<SVGSVGElement | null>(null);
  const customInpPath = searchParams.get("inp");
  const customOutPath = searchParams.get("out");
  const customCsvPath = searchParams.get("csv");
  const isCustomSource = !runId;

  useEffect(() => {
    if (runId) {
      fetchViewerArtifacts(runId)
        .then((items) => {
          setArtifacts(items);
          setSelectedArtifactId(items[0]?.artifact_id ?? "");
          setViewBox(DEFAULT_VIEW_BOX);
          setTimeWindow(null);
        })
        .catch((err) => setError(String(err)));
      return;
    }
    if (!customInpPath || !customOutPath) {
      setArtifacts([]);
      setSelectedArtifactId("");
      setPayload(null);
      return;
    }
    setArtifacts([
      {
        artifact_id: "custom",
        phase: "custom",
        episode_base_path: customOutPath,
        inp_path: customInpPath,
        out_path: customOutPath,
        csv_path: customCsvPath,
      },
    ]);
    setSelectedArtifactId("custom");
    setViewBox(DEFAULT_VIEW_BOX);
    setTimeWindow(null);
  }, [customCsvPath, customInpPath, customOutPath, runId]);

  useEffect(() => {
    setViewBox(DEFAULT_VIEW_BOX);
  }, [selectedArtifactId, customInpPath, customOutPath, runId]);

  useEffect(() => {
    if ((!runId && (!customInpPath || !customOutPath)) || !selectedArtifactId) {
      setPayload(null);
      return;
    }
    setError(null);
    const payloadRequest = runId
      ? fetchViewerPayload(runId, selectedArtifactId, mode, pollutant || null, selectedNodeIds, selectedLinkIds, {
          nodeSelectionExplicit,
          linkSelectionExplicit,
        })
      : fetchCustomViewerPayload(customInpPath ?? "", customOutPath ?? "", customCsvPath, mode, pollutant || null, selectedNodeIds, selectedLinkIds, {
          nodeSelectionExplicit,
          linkSelectionExplicit,
        });
    payloadRequest
      .then((nextPayload) => {
        setPayload(nextPayload);
        if (!nextPayload.available_modes.includes(mode)) {
          setMode(nextPayload.available_modes[0] ?? "hydraulics");
          return;
        }
        if (nextPayload.pollutant) {
          setPollutant(nextPayload.pollutant);
        } else if (!nextPayload.available_pollutants.includes(pollutant)) {
          setPollutant(nextPayload.available_pollutants[0] ?? "");
        }
        setSelectedNodeIds((current) => {
          const filtered = current.filter((id) => nextPayload.nodes.some((node) => node.node_id === id && node.reported));
          return nodeSelectionExplicit ? filtered : nextPayload.selected_node_ids;
        });
        setSelectedLinkIds((current) => {
          const filtered = current.filter((id) => nextPayload.links.some((link) => link.link_id === id && link.reported));
          return linkSelectionExplicit ? filtered : nextPayload.selected_link_ids;
        });
        setTimeIndex((current) => Math.min(current, Math.max(nextPayload.times.length - 1, 0)));
        setTimeWindow((current) => {
          if (!current) {
            return null;
          }
          const maxIndex = Math.max(nextPayload.times.length - 1, 1);
          return {
            start: Math.min(current.start, maxIndex - 1),
            end: Math.min(current.end, maxIndex),
          };
        });
      })
      .catch((err) => setError(String(err)));
  }, [customCsvPath, customInpPath, customOutPath, linkSelectionExplicit, mode, nodeSelectionExplicit, pollutant, runId, selectedArtifactId, selectedNodeKey, selectedLinkKey]);

  const coord = useMemo(() => (payload ? normalizeCoordinates(payload) : null), [payload]);
  const hasTimeSeries = Boolean(payload?.data_available && payload.times.length > 0);
  const mapSymbolScale = useMemo(
    () => clamp(Math.min(viewBox.width / VIEWBOX_WIDTH, viewBox.height / VIEWBOX_HEIGHT), MIN_SYMBOL_SCALE, MAX_SYMBOL_SCALE),
    [viewBox.height, viewBox.width],
  );

  const nodeColorMap = useMemo(
    () => new Map(selectedNodeIds.map((nodeId, index) => [nodeId, NODE_COLORS[index % NODE_COLORS.length]])),
    [selectedNodeIds],
  );
  const linkColorMap = useMemo(
    () => new Map(selectedLinkIds.map((linkId, index) => [linkId, LINK_COLORS[index % LINK_COLORS.length]])),
    [selectedLinkIds],
  );

  const nodeValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.nodes
      .filter((node) => node.reported)
      .map((node) => payload.node_map_series[node.node_id]?.[timeIndex] ?? 0);
  }, [payload, timeIndex]);
  const nodeEpisodeValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.nodes
      .filter((node) => node.reported)
      .flatMap((node) => payload.node_map_series[node.node_id] ?? []);
  }, [payload]);
  const nodeMin = Math.min(...nodeValues, 0);
  const nodeMax = Math.max(...nodeValues, 1);
  const nodeLegendValues = legendRangeValues(nodeEpisodeValues);
  const nodeLegendMin = nodeLegendValues[0];
  const nodeLegendMid = nodeLegendValues[1];
  const nodeLegendMax = nodeLegendValues[2];
  const linkValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.links
      .filter((link) => link.reported)
      .map((link) => payload.link_series[link.link_id]?.[timeIndex] ?? 0);
  }, [payload, timeIndex]);
  const linkEpisodeValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.links
      .filter((link) => link.reported)
      .flatMap((link) => payload.link_series[link.link_id] ?? []);
  }, [payload]);
  const linkMaxAbs = Math.max(...linkValues.map((value) => Math.abs(value)), 1);
  const outfallValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.nodes
      .filter((node) => node.is_outfall && node.reported)
      .map((node) => payload.outfall_series[node.node_id]?.[timeIndex] ?? 0);
  }, [payload, timeIndex]);
  const outfallMaxAbs = Math.max(...outfallValues.map((value) => Math.abs(value)), 1);
  const floodValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.nodes
      .filter((node) => node.reported)
      .map((node) => payload.flood_map_series[node.node_id]?.[timeIndex] ?? 0);
  }, [payload, timeIndex]);
  const floodEpisodeValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.nodes
      .filter((node) => node.reported)
      .flatMap((node) => payload.flood_map_series[node.node_id] ?? []);
  }, [payload]);
  const floodMax = Math.max(...floodValues, 1);
  const controlValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.control_targets.map((target) => target.values[timeIndex] ?? 0);
  }, [payload, timeIndex]);
  const controlEpisodeValues = useMemo(() => {
    if (!payload) {
      return [];
    }
    return payload.control_targets.flatMap((target) => target.values ?? []);
  }, [payload]);
  const controlMin = Math.min(...controlValues, 0);
  const controlMax = Math.max(...controlValues, 1);
  const flowLegendValues = legendRangeValues(linkEpisodeValues, { absolute: true });
  const floodLegendValues = legendRangeValues(floodEpisodeValues);
  const controlLegendValues = [0, 0.5, 1];

  const totalChart = useMemo<LineSeries[]>(
    () => (payload ? [{ label: payload.total_title, color: "#1f77b4", points: payload.total_series }] : []),
    [payload],
  );
  const precipChart = useMemo<LineSeries[]>(
    () => (payload ? [{ label: "Rainfall", color: "#2563eb", points: payload.precip_series }] : []),
    [payload],
  );
  const timelineLayout = {
    width: 1400,
    height: 82,
    top: 14,
    right: 34,
    bottom: 20,
    left: 34,
  };
  const precipMax = Math.max(...(payload?.precip_series ?? [0]), 0.01);
  const floodUnit = extractUnit(payload?.total_ylabel);
  const linkUnit = extractUnit(payload?.link_ylabel);
  const precipUnit = "mm/h";
  const timelineTickIndexes = useMemo(
    () => buildTimeSliderTickIndexes(payload?.times.length ?? 0),
    [payload?.times.length],
  );
  const nodeChart = useMemo<LineSeries[]>(
    () =>
      payload?.node_panel_series.map((item, index) => ({
        label: item.label,
        color: nodeColorMap.get(item.label) ?? NODE_COLORS[index % NODE_COLORS.length],
        points: item.values,
      })) ?? [],
    [nodeColorMap, payload],
  );
  const linkChart = useMemo<LineSeries[]>(
    () =>
      payload?.link_panel_series.map((item, index) => ({
        label: item.label,
        color: linkColorMap.get(item.label) ?? LINK_COLORS[index % LINK_COLORS.length],
        points: item.values,
      })) ?? [],
    [linkColorMap, payload],
  );
  const controlChart = useMemo<LineSeries[]>(
    () =>
      payload?.control_targets.map((item, index) => ({
        label: item.label,
        color: CONTROL_COLORS[index % CONTROL_COLORS.length],
        points: item.values,
      })) ?? [],
    [payload],
  );

  const filteredNodes = useMemo(
    () => payload?.nodes.filter((node) => node.reported && node.node_id.toLowerCase().includes(nodeSearch.toLowerCase())) ?? [],
    [nodeSearch, payload],
  );
  const filteredLinks = useMemo(
    () => payload?.links.filter((link) => link.reported && link.link_id.toLowerCase().includes(linkSearch.toLowerCase())) ?? [],
    [linkSearch, payload],
  );

  function handleNodeToggle(nodeId: string) {
    setNodeSelectionExplicit(true);
    setSelectedNodeIds((current) => toggleId(current, nodeId));
  }

  function handleLinkToggle(linkId: string) {
    setLinkSelectionExplicit(true);
    setSelectedLinkIds((current) => toggleId(current, linkId));
  }

  function handleSelectablePointerDown(event: React.PointerEvent<SVGElement>) {
    event.stopPropagation();
  }

  function updateTimeFromTimeline(clientX: number, rect: DOMRect) {
    if (!payload) {
      return;
    }
    setTimeIndex(timelineIndexFromClientX(clientX, rect, timelineLayout, payload.times.length));
  }

  function renderLinkPath(link: ViewerLink, coordData: ReturnType<typeof normalizeCoordinates>) {
    return link.points
      .map((point, index) => {
        const x = MAP_LEFT + ((point[0] - coordData.minX) / coordData.width) * (VIEWBOX_WIDTH - MAP_LEFT - MAP_RIGHT);
        const y = VIEWBOX_HEIGHT - MAP_BOTTOM - ((point[1] - coordData.minY) / coordData.height) * (VIEWBOX_HEIGHT - MAP_TOP - MAP_BOTTOM);
        return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
      })
      .join(" ");
  }

  function renderNodePosition(node: ViewerNode, coordData: ReturnType<typeof normalizeCoordinates>) {
    return {
      x: MAP_LEFT + ((node.x - coordData.minX) / coordData.width) * (VIEWBOX_WIDTH - MAP_LEFT - MAP_RIGHT),
      y: VIEWBOX_HEIGHT - MAP_BOTTOM - ((node.y - coordData.minY) / coordData.height) * (VIEWBOX_HEIGHT - MAP_TOP - MAP_BOTTOM),
    };
  }

  function toSvgPoint(event: React.PointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    return {
      x: viewBox.x + ((event.clientX - rect.left) / rect.width) * viewBox.width,
      y: viewBox.y + ((event.clientY - rect.top) / rect.height) * viewBox.height,
    };
  }

  function resetViewBox() {
    setViewBox(DEFAULT_VIEW_BOX);
  }

  function handleMapWheel(event: React.WheelEvent<SVGSVGElement>) {
    event.preventDefault();
    event.stopPropagation();
    const rect = event.currentTarget.getBoundingClientRect();
    const pointerX = viewBox.x + ((event.clientX - rect.left) / rect.width) * viewBox.width;
    const pointerY = viewBox.y + ((event.clientY - rect.top) / rect.height) * viewBox.height;
    const scale = event.deltaY < 0 ? 0.88 : 1.14;
    const nextWidth = clamp(viewBox.width * scale, VIEWBOX_WIDTH * MIN_ZOOM_RATIO, VIEWBOX_WIDTH * MAX_ZOOM_RATIO);
    const nextHeight = clamp(viewBox.height * scale, VIEWBOX_HEIGHT * MIN_ZOOM_RATIO, VIEWBOX_HEIGHT * MAX_ZOOM_RATIO);
    const nextX = pointerX - ((pointerX - viewBox.x) / viewBox.width) * nextWidth;
    const nextY = pointerY - ((pointerY - viewBox.y) / viewBox.height) * nextHeight;
    setViewBox({ x: nextX, y: nextY, width: nextWidth, height: nextHeight });
  }

  function selectByRect(rect: RectState) {
    if (!payload || !coord) {
      return;
    }
    const x0 = Math.min(rect.startX, rect.endX);
    const x1 = Math.max(rect.startX, rect.endX);
    const y0 = Math.min(rect.startY, rect.endY);
    const y1 = Math.max(rect.startY, rect.endY);
    const nodeHits = payload.nodes
      .filter((node) => {
        const pos = renderNodePosition(node, coord);
        return pos.x >= x0 && pos.x <= x1 && pos.y >= y0 && pos.y <= y1;
      })
      .map((node) => node.node_id);
    const linkHits = payload.links
      .filter((link) =>
        link.points.some((point) => {
          const x = MAP_LEFT + ((point[0] - coord.minX) / coord.width) * (VIEWBOX_WIDTH - MAP_LEFT - MAP_RIGHT);
          const y = VIEWBOX_HEIGHT - MAP_BOTTOM - ((point[1] - coord.minY) / coord.height) * (VIEWBOX_HEIGHT - MAP_TOP - MAP_BOTTOM);
          return x >= x0 && x <= x1 && y >= y0 && y <= y1;
        }),
      )
      .map((link) => link.link_id);

    setSelectedNodeIds((current) => (rect.additive ? Array.from(new Set([...current, ...nodeHits])) : nodeHits));
    setSelectedLinkIds((current) => (rect.additive ? Array.from(new Set([...current, ...linkHits])) : linkHits));
    setNodeSelectionExplicit(true);
    setLinkSelectionExplicit(true);
  }

  function handleMapPointerDown(event: React.PointerEvent<SVGSVGElement>) {
    event.preventDefault();
    const point = toSvgPoint(event);
    setDragRect({
      startX: point.x,
      startY: point.y,
      endX: point.x,
      endY: point.y,
      additive: event.shiftKey,
    });
  }

  function handleMapPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    if (!dragRect) {
      return;
    }
    const point = toSvgPoint(event);
    setDragRect({ ...dragRect, endX: point.x, endY: point.y });
  }

  function handleMapPointerUp() {
    if (!dragRect) {
      return;
    }
    const width = Math.abs(dragRect.endX - dragRect.startX);
    const height = Math.abs(dragRect.endY - dragRect.startY);
    if (width > 8 || height > 8) {
      selectByRect(dragRect);
    }
    setDragRect(null);
  }

  if (!runId && (!customInpPath || !customOutPath)) {
    return <p className="error-box">Missing run id or custom INP/OUT paths.</p>;
  }

  return (
    <section>
      <header className="page-header">
        <h2>Viewer</h2>
        {runId ? (
          <p>
            Run: <Link to={`/runs/${runId}`}>{runId}</Link>
          </p>
        ) : (
          <div className="viewer-custom-source-header">
            <p className="muted">Custom source</p>
            <p className="viewer-custom-source-paths">
              <strong>INP:</strong> {customInpPath}
            </p>
            <p className="viewer-custom-source-paths">
              <strong>OUT:</strong> {customOutPath}
            </p>
            {customCsvPath ? (
              <p className="viewer-custom-source-paths">
                <strong>CSV:</strong> {customCsvPath}
              </p>
            ) : null}
          </div>
        )}
      </header>
      {error ? <p className="error-box">{error}</p> : null}
      {artifacts.length === 0 ? (
        <p className="muted">No viewer artifacts found.</p>
      ) : (
        <>
          <div className="viewer-sticky-controls">
            <div className="filter-row viewer-filter-row">
              {isCustomSource ? (
                <span className="viewer-custom-source-label">
                  <strong>Source</strong> custom paths
                </span>
              ) : (
                <label>
                  <span className="viewer-filter-label">Episode</span>
                  <select value={selectedArtifactId} onChange={(event) => setSelectedArtifactId(event.target.value)}>
                    {artifacts.map((item) => (
                      <option key={item.artifact_id} value={item.artifact_id}>
                        {artifactLabel(item)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label>
                <span className="viewer-filter-label">Mode</span>
                <select value={mode} onChange={(event) => setMode(event.target.value)}>
                  {(payload?.available_modes ?? ["hydraulics"]).map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>
              {payload?.available_pollutants.length ? (
                <label>
                  <span className="viewer-filter-label">Pollutant</span>
                  <select value={pollutant} onChange={(event) => setPollutant(event.target.value)} disabled={mode !== "water_quality"}>
                    {payload.available_pollutants.map((item) => (
                      <option key={item} value={item}>
                        {item}
                      </option>
                    ))}
                  </select>
                </label>
              ) : (
                <span className="muted">Water quality not available for this artifact.</span>
              )}
              <button type="button" className="disclosure-button" onClick={() => setSelectionOpen(true)}>
                <span>Selection</span>
                <span className="disclosure-chevron" aria-hidden="true">▾</span>
              </button>
              <button
                type="button"
                className={selectedNodeIds.length || selectedLinkIds.length ? "tab-link" : "tab-link disabled-link"}
                onClick={() => {
                  setNodeSelectionExplicit(true);
                  setLinkSelectionExplicit(true);
                  setSelectedNodeIds([]);
                  setSelectedLinkIds([]);
                }}
              >
                Clear selection
              </button>
              <button type="button" className={timeWindow ? "tab-link" : "tab-link disabled-link"} onClick={() => setTimeWindow(null)}>
                Reset time zoom
              </button>
            </div>
            {payload && hasTimeSeries ? (
              <div className="timeline-selector-block timeline-selector-inline">
                <div className="timeline-selector-header">
                  <strong>Time Slider</strong>
                  <strong className="timeline-selector-time">{formatTimeSliderHeader(payload.times[timeIndex])}</strong>
                  <strong className="timeline-selector-precip">{(payload.precip_series[timeIndex] ?? 0).toFixed(2)} {precipUnit}</strong>
                </div>

                {(() => {
                  const innerWidth =
                    timelineLayout.width - timelineLayout.left - timelineLayout.right;

                  const selectedX =
                    timelineLayout.left +
                    (timeIndex / Math.max(payload.times.length - 1, 1)) * innerWidth;

                  return (
                    <svg
                      viewBox={`0 0 ${timelineLayout.width} ${timelineLayout.height}`}
                      className="chart-svg timeline-selector-chart"
                      role="img"
                      onMouseDown={(event) => {
                        const rect = event.currentTarget.getBoundingClientRect();
                        updateTimeFromTimeline(event.clientX, rect);
                        setTimelineDragging(true);
                      }}
                      onMouseMove={(event) => {
                        if (!timelineDragging) {
                          return;
                        }
                        const rect = event.currentTarget.getBoundingClientRect();
                        updateTimeFromTimeline(event.clientX, rect);
                      }}
                      onMouseUp={() => setTimelineDragging(false)}
                      onMouseLeave={() => setTimelineDragging(false)}
                    >
                      <line
                        x1={timelineLayout.left}
                        y1={timelineLayout.height - timelineLayout.bottom}
                        x2={timelineLayout.width - timelineLayout.right}
                        y2={timelineLayout.height - timelineLayout.bottom}
                        stroke="#c8d2c8"
                        strokeWidth="8"
                        strokeLinecap="round"
                      />

                      <line
                        x1={timelineLayout.left}
                        y1={timelineLayout.height - timelineLayout.bottom}
                        x2={timelineLayout.width - timelineLayout.right}
                        y2={timelineLayout.height - timelineLayout.bottom}
                        stroke="#173d2c"
                        strokeWidth="2"
                        strokeLinecap="round"
                      />

                      {payload.precip_series.map((value, index) => {
                        const innerHeight =
                          timelineLayout.height -
                          timelineLayout.top -
                          timelineLayout.bottom -
                          10;

                        const step =
                          innerWidth / Math.max(payload.precip_series.length, 1);

                        const barWidth = Math.max(step * 0.6, 1);
                        const centerX = timelineLayout.left + index * step;
                        const barHeight = innerHeight * (value / precipMax);
                        const y = timelineLayout.height - timelineLayout.bottom - barHeight;

                        return (
                          <rect
                            key={index}
                            x={centerX - barWidth / 2}
                            y={y}
                            width={barWidth}
                            height={Math.max(barHeight, value > 0 ? 1.5 : 0)}
                            rx="1.5"
                            fill={index === timeIndex ? "#173d2c" : "#74a9ff"}
                            opacity={index === timeIndex ? 0.95 : 0.72}
                          />
                        );
                      })}

                      {timelineTickIndexes.map((index) => {
                        const x =
                          timelineLayout.left +
                          (index / Math.max(payload.times.length - 1, 1)) * innerWidth;
                        const isFirst = index === timelineTickIndexes[0];
                        const isLast = index === timelineTickIndexes[timelineTickIndexes.length - 1];
                        return (
                          <g key={`timeline-tick-${index}`}>
                            <line
                              x1={x}
                              y1={timelineLayout.height - timelineLayout.bottom}
                              x2={x}
                              y2={timelineLayout.height - timelineLayout.bottom + 4}
                              stroke="#9aa79b"
                              strokeWidth="1"
                            />
                            <text
                              x={x}
                              y={timelineLayout.height - 3}
                              textAnchor={isFirst ? "start" : isLast ? "end" : "middle"}
                              fontSize="10"
                              fill="#687364"
                            >
                              {formatTimeSliderTick(payload.times[index])}
                            </text>
                          </g>
                        );
                      })}

                      <line
                        x1={selectedX}
                        y1={timelineLayout.height - timelineLayout.bottom}
                        x2={selectedX}
                        y2={timelineLayout.height - timelineLayout.bottom + 9}
                        stroke="#111827"
                        strokeWidth="2"
                      />

                      <circle
                        cx={selectedX}
                        cy={timelineLayout.height - timelineLayout.bottom}
                        r="7"
                        fill="#ffffff"
                        stroke="#111827"
                        strokeWidth="2.5"
                      />

                      <line
                        x1={selectedX}
                        y1={timelineLayout.top + 2}
                        x2={selectedX}
                        y2={timelineLayout.height - timelineLayout.bottom - 12}
                        stroke="#111827"
                        strokeDasharray="3 4"
                        opacity="0.65"
                      />
                    </svg>
                  );
                })()}
              </div>
            ) : null}
            {payload?.warning_message ? <p className="muted">{payload.warning_message}</p> : null}
          </div>
          {!payload ? (
            <p>Loading viewer payload...</p>
          ) : (
            <>
              <div className="viewer-layout">
                <article className="card viewer-main-card">
                  <div className="viewer-map-header">
                    <h3>Network map</h3>
                  </div>
                  {coord ? (
                    <div className="viewer-map-frame" onWheelCapture={(event) => event.preventDefault()}>
                      <svg
                        ref={svgRef}
                        viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.width} ${viewBox.height}`}
                        className="chart-svg viewer-map"
                        role="img"
                        onPointerDown={handleMapPointerDown}
                        onPointerMove={handleMapPointerMove}
                        onPointerUp={handleMapPointerUp}
                        onPointerLeave={handleMapPointerUp}
                        onWheel={handleMapWheel}
                      >
                        <defs>
                          <linearGradient id="nodeScaleFixed" x1="0%" x2="100%" y1="0%" y2="0%">
                            <stop offset="0%" stopColor="#2b6cb0" />
                            <stop offset="50%" stopColor="#2f9e44" />
                            <stop offset="100%" stopColor="#f59f00" />
                          </linearGradient>
                        </defs>
                        {payload.links.map((link) => {
                          const selected = selectedLinkIds.includes(link.link_id);
                          const path = renderLinkPath(link, coord);
                          const hasLinkData = Object.prototype.hasOwnProperty.call(payload.link_series, link.link_id);
                          const flowValue = hasLinkData ? (payload.link_series[link.link_id]?.[timeIndex] ?? 0) : 0;
                          const flowWidth = hasLinkData
                            ? 1.25 + 8 * (Math.abs(flowValue) / linkMaxAbs)
                            : link.reported
                              ? 1.55
                              : 1.35;
                          const stroke = hasLinkData ? "#5b6470" : link.reported ? "#8f99a5" : "#b7c0c9";
                          const opacity = hasLinkData ? 0.82 : link.reported ? 0.82 : 0.72;
                          return (
                            <g key={link.link_id}>
                              <path
                                d={path}
                                fill="none"
                                stroke={stroke}
                                strokeWidth={flowWidth}
                                strokeLinecap="round"
                                strokeLinejoin="round"
                                opacity={opacity}
                                vectorEffect="non-scaling-stroke"
                                onPointerDown={link.reported ? handleSelectablePointerDown : undefined}
                                onClick={
                                  link.reported
                                    ? (event) => {
                                        event.stopPropagation();
                                        handleLinkToggle(link.link_id);
                                      }
                                    : undefined
                                }
                              />
                              {selected && link.reported ? (
                                <path
                                  d={path}
                                  fill="none"
                                  stroke="#111827"
                                  strokeWidth="1.8"
                                  strokeDasharray="8 6"
                                  strokeLinecap="round"
                                  strokeLinejoin="round"
                                  opacity="0.96"
                                  vectorEffect="non-scaling-stroke"
                                  pointerEvents="none"
                                />
                              ) : null}
                            </g>
                          );
                        })}
                        {payload.nodes.map((node) => {
                          const position = renderNodePosition(node, coord);
                          const selected = selectedNodeIds.includes(node.node_id);
                          const hasNodeData = Object.prototype.hasOwnProperty.call(payload.node_map_series, node.node_id);
                          const value = hasNodeData ? (payload.node_map_series[node.node_id]?.[timeIndex] ?? 0) : 0;
                          const flood = hasNodeData ? (payload.flood_map_series[node.node_id]?.[timeIndex] ?? 0) : 0;
                          const hasOutfallData = Object.prototype.hasOwnProperty.call(payload.outfall_series, node.node_id);
                          const fill = hasNodeData ? valueColor(value, nodeMin, nodeMax) : node.reported ? "#aeb9c4" : "#cdd5dc";
                          const stroke = hasNodeData ? "#ffffff" : node.reported ? "#65717e" : "#8793a0";
                          const radius = 5.5 * mapSymbolScale;
                          const selectionRadius = radius + 3.2 * mapSymbolScale;
                          const floodRadius = radius + 7.0 * mapSymbolScale;
                          if (node.is_outfall) {
                            const outfallValue = hasOutfallData ? (payload.outfall_series[node.node_id]?.[timeIndex] ?? 0) : 0;
                            const triangleSize = hasOutfallData
                              ? (7 + 7 * (Math.abs(outfallValue) / outfallMaxAbs)) * mapSymbolScale
                              : 7 * mapSymbolScale;
                            const trianglePoints = `${position.x},${position.y - triangleSize} ${position.x - triangleSize * 0.86},${position.y + triangleSize * 0.62} ${position.x + triangleSize * 0.86},${position.y + triangleSize * 0.62}`;
                            return (
                              <g
                                key={node.node_id}
                                onPointerDown={node.reported ? handleSelectablePointerDown : undefined}
                                onClick={
                                  node.reported
                                    ? (event) => {
                                        event.stopPropagation();
                                        handleNodeToggle(node.node_id);
                                      }
                                    : undefined
                                }
                              >
                                {selected && node.reported ? <circle cx={position.x} cy={position.y} r={selectionRadius + 1.4 * mapSymbolScale} fill="none" stroke="#111827" strokeWidth="2.4" vectorEffect="non-scaling-stroke" /> : null}
                                {hasNodeData && flood > 0 ? <circle cx={position.x} cy={position.y} r={floodRadius} fill="none" stroke="#dc2626" strokeWidth="2.2" vectorEffect="non-scaling-stroke" /> : null}
                                <polygon points={trianglePoints} fill={fill} stroke={hasNodeData ? "#111827" : node.reported ? "#65717e" : "#8793a0"} strokeWidth="1.4" vectorEffect="non-scaling-stroke" opacity={node.reported ? 1 : 0.82} />
                                {hasNodeData ? (
                                  <text x={position.x + 8 * mapSymbolScale} y={position.y - 8 * mapSymbolScale} fontSize={10 * mapSymbolScale} pointerEvents="none">
                                    {node.node_id}
                                  </text>
                                ) : null}
                              </g>
                            );
                          }
                          if (node.is_storage) {
                            return (
                              <g
                                key={node.node_id}
                                onPointerDown={node.reported ? handleSelectablePointerDown : undefined}
                                onClick={
                                  node.reported
                                    ? (event) => {
                                        event.stopPropagation();
                                        handleNodeToggle(node.node_id);
                                      }
                                    : undefined
                                }
                              >
                                {selected && node.reported ? <rect x={position.x - selectionRadius} y={position.y - selectionRadius} width={selectionRadius * 2} height={selectionRadius * 2} fill="none" stroke="#111827" strokeWidth="2.4" vectorEffect="non-scaling-stroke" /> : null}
                                {hasNodeData && flood > 0 ? <circle cx={position.x} cy={position.y} r={floodRadius} fill="none" stroke="#dc2626" strokeWidth="2.2" vectorEffect="non-scaling-stroke" /> : null}
                                <rect x={position.x - radius} y={position.y - radius} width={radius * 2} height={radius * 2} fill={fill} stroke={stroke} strokeWidth="1.2" vectorEffect="non-scaling-stroke" opacity={node.reported ? 1 : 0.82} />
                                {hasNodeData ? (
                                  <text x={position.x + 7 * mapSymbolScale} y={position.y - 7 * mapSymbolScale} fontSize={10 * mapSymbolScale} pointerEvents="none">
                                    {node.node_id}
                                  </text>
                                ) : null}
                              </g>
                            );
                          }
                          return (
                            <g
                              key={node.node_id}
                              onPointerDown={node.reported ? handleSelectablePointerDown : undefined}
                              onClick={
                                node.reported
                                  ? (event) => {
                                      event.stopPropagation();
                                      handleNodeToggle(node.node_id);
                                    }
                                  : undefined
                              }
                            >
                              {selected && node.reported ? <circle cx={position.x} cy={position.y} r={selectionRadius} fill="none" stroke="#111827" strokeWidth="2.4" vectorEffect="non-scaling-stroke" /> : null}
                              {hasNodeData && flood > 0 ? <circle cx={position.x} cy={position.y} r={floodRadius} fill="none" stroke="#dc2626" strokeWidth="2.2" vectorEffect="non-scaling-stroke" /> : null}
                              <circle cx={position.x} cy={position.y} r={radius} fill={fill} stroke={stroke} strokeWidth="1.2" vectorEffect="non-scaling-stroke" opacity={node.reported ? 1 : 0.82} />
                              {hasNodeData ? (
                                <text x={position.x + 7 * mapSymbolScale} y={position.y - 7 * mapSymbolScale} fontSize={10 * mapSymbolScale} pointerEvents="none">
                                  {node.node_id}
                                </text>
                              ) : null}
                            </g>
                          );
                        })}
                        {payload.control_targets.map((item) => {
                          const link = payload.links.find((candidate) => candidate.link_id === item.link_id);
                          if (!link || link.points.length === 0) {
                            return null;
                          }
                          const mid = polylineMidpoint(link.points);
                          const x = MAP_LEFT + ((mid[0] - coord.minX) / coord.width) * (VIEWBOX_WIDTH - MAP_LEFT - MAP_RIGHT);
                          const y = VIEWBOX_HEIGHT - MAP_BOTTOM - ((mid[1] - coord.minY) / coord.height) * (VIEWBOX_HEIGHT - MAP_TOP - MAP_BOTTOM);
                          const raw = item.values[timeIndex] ?? 0;
                          const frameWidth = 7.2 * mapSymbolScale;
                          const frameHeight = 16.8 * mapSymbolScale;
                          const fillHeight = Math.max(3.6 * mapSymbolScale, Math.min(frameHeight, raw * frameHeight));
                          return (
                            <g key={item.label}>
                              <rect x={x - frameWidth / 2} y={y - frameHeight / 2} width={frameWidth} height={frameHeight} fill="#ffffff" stroke="#111827" vectorEffect="non-scaling-stroke" />
                              <rect x={x - frameWidth / 2} y={y + frameHeight / 2 - fillHeight} width={frameWidth} height={fillHeight} fill="#16a34a" />
                            </g>
                          );
                        })}
                        {dragRect ? (
                          <rect
                            x={Math.min(dragRect.startX, dragRect.endX)}
                            y={Math.min(dragRect.startY, dragRect.endY)}
                            width={Math.abs(dragRect.endX - dragRect.startX)}
                            height={Math.abs(dragRect.endY - dragRect.startY)}
                            fill="rgba(29,78,216,0.12)"
                            stroke="#1d4ed8"
                            strokeDasharray="6 4"
                          />
                        ) : null}
                      </svg>
                      <button type="button" className="tab-button viewer-map-reset-button" onClick={resetViewBox}>
                        Reset zoom
                      </button>
                    </div>
                  ) : null}
                </article>
                <aside className="card viewer-legend-card">
                  <h3>Map legend</h3>
                  <div className="viewer-map-legend-panel">
                    <div className="viewer-map-legend-box">
                      <h4>{payload.map_label}</h4>
                      <div className="viewer-map-gradient" />
                      <div className="viewer-map-legend-values">
                        <span>{nodeLegendMin.toFixed(2)}</span>
                        <span>{nodeLegendMid.toFixed(2)}</span>
                        <span>{nodeLegendMax.toFixed(2)}</span>
                      </div>
                    </div>
                    <div className="viewer-map-legend-box">
                      <h4>{linkUnit ? `Flow ${formatDisplayText(linkUnit)}` : "Flow"}</h4>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-line-sample viewer-line-sample-low" />
                        <span>{flowLegendValues[0].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-line-sample viewer-line-sample-mid" />
                        <span>{flowLegendValues[1].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-line-sample viewer-line-sample-high" />
                        <span>{flowLegendValues[2].toFixed(2)}</span>
                      </div>
                    </div>
                    <div className="viewer-map-legend-box">
                      <h4>{floodUnit ? `Flooding ${formatDisplayText(floodUnit)}` : "Flooding"}</h4>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-ring-sample viewer-ring-sample-low" />
                        <span>{floodLegendValues[0].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-ring-sample viewer-ring-sample-mid" />
                        <span>{floodLegendValues[1].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-ring-sample viewer-ring-sample-high" />
                        <span>{floodLegendValues[2].toFixed(2)}</span>
                      </div>
                    </div>
                    <div className="viewer-map-legend-box">
                      <h4>Control target</h4>
                      <div className="viewer-map-legend-row viewer-map-legend-row-tall">
                        <span className="viewer-control-sample viewer-control-sample-low" />
                        <span>{controlLegendValues[0].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row viewer-map-legend-row-tall">
                        <span className="viewer-control-sample viewer-control-sample-mid" />
                        <span>{controlLegendValues[1].toFixed(2)}</span>
                      </div>
                      <div className="viewer-map-legend-row viewer-map-legend-row-tall">
                        <span className="viewer-control-sample viewer-control-sample-high" />
                        <span>{controlLegendValues[2].toFixed(2)}</span>
                      </div>
                    </div>
                    <div className="viewer-map-legend-box">
                      <h4>Network symbols</h4>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-node-sample" />
                        <span>Junction</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-storage-sample" />
                        <span>Storage</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-outfall-sample" />
                        <span>Outfall</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-selected-ring-sample" />
                        <span>Selection</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-flood-ring-sample" />
                        <span>Flooding ring</span>
                      </div>
                      <div className="viewer-map-legend-row">
                        <span className="viewer-line-sample" style={{ background: "#c7ced6", opacity: 0.7 }} />
                        <span>Not reported in OUT</span>
                      </div>
                    </div>
                  </div>
                </aside>
              </div>

              {selectionOpen ? (
                <div className="viewer-selection-overlay" onClick={() => setSelectionOpen(false)}>
                  <aside className="card viewer-selection-panel" onClick={(event) => event.stopPropagation()}>
                    <div className="viewer-selection-header">
                      <h3>Selection</h3>
                      <button type="button" className="tab-button" onClick={() => setSelectionOpen(false)}>Close</button>
                    </div>
                    <p className="muted">Click nodes or links. Drag rectangle selects. Shift adds. Mouse wheel zooms.</p>
                    <div className="selection-group">
                      <label>
                        Node search
                        <input type="text" value={nodeSearch} onChange={(event) => setNodeSearch(event.target.value)} placeholder="filter nodes" />
                      </label>
                      <div className="selection-pills scroll-pills">
                        {filteredNodes.map((node) => (
                          <button
                            key={node.node_id}
                            className={selectedNodeIds.includes(node.node_id) ? "pill-button active" : "pill-button"}
                            onClick={() => handleNodeToggle(node.node_id)}
                          >
                            {node.node_id}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="selection-group">
                      <label>
                        Link search
                        <input type="text" value={linkSearch} onChange={(event) => setLinkSearch(event.target.value)} placeholder="filter links" />
                      </label>
                      <div className="selection-pills scroll-pills">
                        {filteredLinks.map((link) => (
                          <button
                            key={link.link_id}
                            className={selectedLinkIds.includes(link.link_id) ? "pill-button active" : "pill-button"}
                            onClick={() => handleLinkToggle(link.link_id)}
                          >
                            {link.link_id}
                          </button>
                        ))}
                      </div>
                    </div>
                  </aside>
                </div>
              ) : null}

              {hasTimeSeries ? (
                <div className="viewer-plots">
                  <article className="card plot-card-wide">
                    <h3>{formatDisplayText(payload.total_title)}</h3>
                    <SimpleLineChart series={totalChart} cursorIndex={timeIndex} yLabel={formatDisplayText(payload.total_ylabel)} onSelectIndex={setTimeIndex} height={220} xWindow={timeWindow} onWindowChange={setTimeWindow} />
                  </article>
                  <article className="card plot-card-wide">
                    <h3>{formatDisplayText(payload.node_ylabel)}</h3>
                    <SimpleLineChart series={nodeChart} cursorIndex={timeIndex} yLabel={formatDisplayText(payload.node_ylabel)} onSelectIndex={setTimeIndex} height={220} xWindow={timeWindow} onWindowChange={setTimeWindow} />
                  </article>
                  <article className="card plot-card-wide">
                    <h3>{formatDisplayText(payload.link_ylabel)}</h3>
                    <SimpleLineChart series={linkChart} cursorIndex={timeIndex} yLabel={formatDisplayText(payload.link_ylabel)} onSelectIndex={setTimeIndex} height={220} xWindow={timeWindow} onWindowChange={setTimeWindow} />
                  </article>
                  <article className="card plot-card-wide">
                    <h3>Control target settings</h3>
                    <SimpleLineChart series={controlChart} cursorIndex={timeIndex} yLabel="Control target" onSelectIndex={setTimeIndex} height={220} xWindow={timeWindow} onWindowChange={setTimeWindow} />
                  </article>
                  <article className="card plot-card-wide">
                    <h3>{`System precipitation ${precipUnit}`}</h3>
                    <SimpleLineChart series={precipChart} cursorIndex={timeIndex} yLabel={precipUnit} onSelectIndex={setTimeIndex} height={220} xWindow={timeWindow} onWindowChange={setTimeWindow} />
                  </article>
                </div>
              ) : (
                <div className="viewer-plots">
                  <article className="card plot-card-wide">
                    <h3>Series unavailable</h3>
                    <p className="muted">This viewer payload is running in map-only fallback mode.</p>
                  </article>
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
