import { useEffect, useMemo, useState, type MouseEvent } from "react";

export type LineSeries = {
  label: string;
  color: string;
  points: number[];
};

type BarDatum = {
  label: string;
  value: number;
  color: string;
};

export type IndexWindow = {
  start: number;
  end: number;
};

function formatDisplayText(value: string) {
  return value.split("m^3/s").join("m³/s");
}

function chartBounds(values: number[]) {
  const min = Math.min(...values, 0);
  const max = Math.max(...values, 1);
  const span = max - min || 1;
  return { min, max, span };
}

export function SimpleLineChart({
  series,
  width = 980,
  height = 420,
  cursorIndex,
  yLabel,
  onSelectIndex,
  xWindow,
  onWindowChange,
}: {
  series: LineSeries[];
  width?: number;
  height?: number;
  cursorIndex?: number;
  yLabel?: string;
  onSelectIndex?: (index: number) => void;
  xWindow?: IndexWindow | null;
  onWindowChange?: (window: IndexWindow | null) => void;
}) {
  const [hiddenLabels, setHiddenLabels] = useState<string[]>([]);
  const [dragStartPx, setDragStartPx] = useState<number | null>(null);
  const [dragCurrentPx, setDragCurrentPx] = useState<number | null>(null);

  useEffect(() => {
    setHiddenLabels((current) => current.filter((label) => series.some((item) => item.label === label)));
  }, [series]);

  const visibleSeries = useMemo(
    () => series.filter((item) => !hiddenLabels.includes(item.label)),
    [hiddenLabels, series],
  );
  const allValues = visibleSeries.flatMap((item) => item.points);
  if (allValues.length === 0) {
    return <p className="muted">No chart data.</p>;
  }
  const { min, max, span } = chartBounds(allValues);
  const left = 72;
  const right = 28;
  const top = 24;
  const bottom = 42;
  const innerWidth = width - left - right;
  const innerHeight = height - top - bottom;
  const maxLength = Math.max(...visibleSeries.map((item) => item.points.length), 2);
  const defaultWindow: IndexWindow = { start: 0, end: Math.max(maxLength - 1, 1) };
  const resolvedWindow = {
    start: Math.max(0, Math.min(xWindow?.start ?? defaultWindow.start, maxLength - 1)),
    end: Math.max(1, Math.min(xWindow?.end ?? defaultWindow.end, maxLength - 1)),
  };
  const windowStart = Math.min(resolvedWindow.start, resolvedWindow.end - 1);
  const windowEnd = Math.max(resolvedWindow.end, windowStart + 1);
  const visibleSpan = Math.max(windowEnd - windowStart, 1);
  const ticks = [min, min + span / 2, max];
  const cursorX =
    cursorIndex !== undefined && cursorIndex >= windowStart && cursorIndex <= windowEnd
      ? left + ((cursorIndex - windowStart) / visibleSpan) * innerWidth
      : null;

  function linePath(points: number[]) {
    const sliced = points.slice(windowStart, windowEnd + 1);
    return points
      .slice(windowStart, windowEnd + 1)
      .map((value, index) => {
        const x = left + (index / Math.max(sliced.length - 1, 1)) * innerWidth;
        const y = top + innerHeight - ((value - min) / span) * innerHeight;
        return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
      })
      .join(" ");
  }

  function pxToIndex(px: number) {
    const normalized = Math.min(Math.max((px - left) / innerWidth, 0), 1);
    return windowStart + Math.round(normalized * visibleSpan);
  }

  function handlePointerDown(event: MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - rect.left) / rect.width) * width;
    setDragStartPx(px);
    setDragCurrentPx(px);
  }

  function handlePointerMove(event: MouseEvent<SVGSVGElement>) {
    if (dragStartPx === null) {
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - rect.left) / rect.width) * width;
    setDragCurrentPx(px);
  }

  function handlePointerUp() {
    if (dragStartPx === null || dragCurrentPx === null) {
      setDragStartPx(null);
      setDragCurrentPx(null);
      return;
    }
    const delta = Math.abs(dragCurrentPx - dragStartPx);
    if (delta > 10 && onWindowChange) {
      const start = pxToIndex(Math.min(dragStartPx, dragCurrentPx));
      const end = pxToIndex(Math.max(dragStartPx, dragCurrentPx));
      onWindowChange({ start, end: Math.max(end, start + 1) });
    } else if (onSelectIndex) {
      onSelectIndex(pxToIndex(dragCurrentPx));
    }
    setDragStartPx(null);
    setDragCurrentPx(null);
  }

  function toggleLabel(label: string) {
    setHiddenLabels((current) => (current.includes(label) ? current.filter((item) => item !== label) : [...current, label]));
  }

  const brushRect =
    dragStartPx !== null && dragCurrentPx !== null && Math.abs(dragCurrentPx - dragStartPx) > 10
      ? {
          x: Math.min(dragStartPx, dragCurrentPx),
          width: Math.abs(dragCurrentPx - dragStartPx),
        }
      : null;

  return (
    <div className="chart-block">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart-svg interactive-chart"
        role="img"
        onMouseDown={handlePointerDown}
        onMouseMove={handlePointerMove}
        onMouseUp={handlePointerUp}
        onMouseLeave={handlePointerUp}
        onDoubleClick={() => onWindowChange?.(null)}
      >
        <line x1={left} y1={top} x2={left} y2={top + innerHeight} stroke="#8ca08e" />
        <line x1={left} y1={top + innerHeight} x2={left + innerWidth} y2={top + innerHeight} stroke="#8ca08e" />
        {ticks.map((tick) => {
          const y = top + innerHeight - ((tick - min) / span) * innerHeight;
          return (
            <g key={tick}>
              <line x1={left - 4} y1={y} x2={left + innerWidth} y2={y} stroke="#eef3ec" />
              <text x={left - 10} y={y + 4} textAnchor="end" fontSize="11">
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}
        {cursorX !== null ? <line x1={cursorX} y1={top} x2={cursorX} y2={top + innerHeight} stroke="#111827" strokeDasharray="4 4" /> : null}
        {visibleSeries.map((item) => (
          <path key={item.label} d={linePath(item.points)} fill="none" stroke={item.color} strokeWidth="2.4" />
        ))}
        {brushRect ? <rect x={brushRect.x} y={top} width={brushRect.width} height={innerHeight} fill="rgba(37,99,235,0.12)" stroke="#2563eb" strokeDasharray="4 4" /> : null}
        {yLabel ? (
          <text x={18} y={top + innerHeight / 2} fontSize="12" transform={`rotate(-90 18 ${top + innerHeight / 2})`}>
            {formatDisplayText(yLabel)}
          </text>
        ) : null}
      </svg>
      {xWindow ? <p className="muted chart-hint">Drag to zoom window. Double-click to reset.</p> : <p className="muted chart-hint">Click to move cursor. Drag to zoom. Double-click to reset.</p>}
      <div className="legend-row">
        {series.map((item) => {
          const hidden = hiddenLabels.includes(item.label);
          return (
            <button key={item.label} type="button" className={hidden ? "legend-button muted-legend" : "legend-button"} onClick={() => toggleLabel(item.label)}>
              <span className="legend-swatch" style={{ backgroundColor: item.color }} />
              {item.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function SimpleBarChart({ items, width = 820, height = 280 }: { items: BarDatum[]; width?: number; height?: number }) {
  if (items.length === 0) {
    return <p className="muted">No chart data.</p>;
  }
  const max = Math.max(...items.map((item) => item.value), 1);
  const left = 28;
  const right = 18;
  const top = 18;
  const bottom = 48;
  const innerWidth = width - left - right;
  const innerHeight = height - top - bottom;
  const barWidth = innerWidth / items.length;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img">
      <line x1={left} y1={top + innerHeight} x2={left + innerWidth} y2={top + innerHeight} stroke="#8ca08e" />
      {items.map((item, index) => {
        const valueHeight = (item.value / max) * innerHeight;
        const x = left + index * barWidth + 8;
        const y = top + innerHeight - valueHeight;
        const rectWidth = Math.max(barWidth - 16, 10);
        return (
          <g key={item.label}>
            <rect x={x} y={y} width={rectWidth} height={valueHeight} fill={item.color} rx="4" />
            <text x={x + rectWidth / 2} y={top + innerHeight + 18} textAnchor="middle" fontSize="11">
              {item.label}
            </text>
            <text x={x + rectWidth / 2} y={Math.max(y - 6, 12)} textAnchor="middle" fontSize="11">
              {item.value.toFixed(0)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
