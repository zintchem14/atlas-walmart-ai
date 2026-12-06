import {useMemo, useState} from 'react';
import type {WalmartForecastPoint, WalmartHistoryPoint, WalmartTestBacktestPoint} from '../types/models';

interface ForecastChartProps {
  mode: 'forecast';
  history: WalmartHistoryPoint[];
  forecast: WalmartForecastPoint[];
}

interface BacktestChartProps {
  mode: 'backtest';
  backtest: WalmartTestBacktestPoint[];
}

type WalmartChartProps = ForecastChartProps | BacktestChartProps;

interface UnifiedPoint {
  date: string;
  actual?: number;
  central?: number;
  lower80?: number;
  upper80?: number;
  isForecast: boolean;
}

function formatDateFr(iso: string): string {
  const [y, m, d] = iso.split('-');
  if (!y || !m || !d) return iso;
  return `${d}/${m}/${y}`;
}

function formatMonthFr(iso: string): string {
  const months = ['janv.', 'févr.', 'mars', 'avr.', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.'];
  const [y, m] = iso.split('-');
  const idx = Number(m) - 1;
  if (idx < 0 || idx > 11) return iso;
  return `${months[idx]} ${y.slice(2)}`;
}

export function WalmartChart(props: WalmartChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const points = useMemo<UnifiedPoint[]>(() => {
    if (props.mode === 'backtest') {
      return props.backtest.map((b) => ({
        date: b.date,
        actual: b.actual,
        central: b.central,
        lower80: b.lower80,
        upper80: b.upper80,
        isForecast: true,
      }));
    }

    const histPts: UnifiedPoint[] = props.history.map((h) => ({
      date: h.date,
      actual: h.close,
      isForecast: false,
    }));
    const lastHist = props.history[props.history.length - 1];
    const fcPts: UnifiedPoint[] = props.forecast.map((f) => ({
      date: f.date,
      central: f.central,
      lower80: f.lower80,
      upper80: f.upper80,
      isForecast: true,
    }));

    // Ancre la bande rose au dernier cours réel pour une continuité visuelle propre
    if (lastHist && fcPts.length > 0) {
      histPts[histPts.length - 1] = {
        ...histPts[histPts.length - 1],
        central: lastHist.close,
        lower80: lastHist.close,
        upper80: lastHist.close,
      };
    }

    return [...histPts, ...fcPts];
  }, [props]);

  const width = 920;
  const height = 360;
  const padL = 62;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const {minY, maxY, yTicks} = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of points) {
      for (const v of [p.actual, p.central, p.lower80, p.upper80]) {
        if (v !== undefined) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 80;
      hi = 100;
    }
    const span = Math.max(2, hi - lo);
    const paddedLo = lo - span * 0.08;
    const paddedHi = hi + span * 0.08;
    const ticks: number[] = [];
    const stepCount = 5;
    for (let i = 0; i <= stepCount; i++) {
      ticks.push(+(paddedLo + ((paddedHi - paddedLo) * i) / stepCount).toFixed(2));
    }
    return {minY: paddedLo, maxY: paddedHi, yTicks: ticks};
  }, [points]);

  const xOf = (idx: number) =>
    padL + (points.length <= 1 ? 0 : (idx / (points.length - 1)) * plotW);
  const yOf = (val: number) =>
    padT + plotH - ((val - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const actualPath = useMemo(() => {
    const segs: string[] = [];
    points.forEach((p, idx) => {
      if (p.actual !== undefined) {
        segs.push(`${segs.length === 0 ? 'M' : 'L'} ${xOf(idx).toFixed(1)} ${yOf(p.actual).toFixed(1)}`);
      }
    });
    return segs.join(' ');
  }, [points, minY, maxY]);

  const forecastIndices = useMemo(
    () =>
      points
        .map((p, idx) => (p.central !== undefined ? idx : -1))
        .filter((idx) => idx !== -1),
    [points],
  );

  const centralPath = useMemo(() => {
    return forecastIndices
      .map((idx, k) => `${k === 0 ? 'M' : 'L'} ${xOf(idx).toFixed(1)} ${yOf(points[idx].central!).toFixed(1)}`)
      .join(' ');
  }, [forecastIndices, points, minY, maxY]);

  const bandAreaPath = useMemo(() => {
    if (forecastIndices.length < 2) return '';
    const upper = forecastIndices
      .map((idx, k) => `${k === 0 ? 'M' : 'L'} ${xOf(idx).toFixed(1)} ${yOf(points[idx].upper80!).toFixed(1)}`)
      .join(' ');
    const lower = [...forecastIndices]
      .reverse()
      .map((idx) => `L ${xOf(idx).toFixed(1)} ${yOf(points[idx].lower80!).toFixed(1)}`)
      .join(' ');
    return `${upper} ${lower} Z`;
  }, [forecastIndices, points, minY, maxY]);

  const upperDashPath = useMemo(() => {
    return forecastIndices
      .map((idx, k) => `${k === 0 ? 'M' : 'L'} ${xOf(idx).toFixed(1)} ${yOf(points[idx].upper80!).toFixed(1)}`)
      .join(' ');
  }, [forecastIndices, points, minY, maxY]);

  const lowerDashPath = useMemo(() => {
    return forecastIndices
      .map((idx, k) => `${k === 0 ? 'M' : 'L'} ${xOf(idx).toFixed(1)} ${yOf(points[idx].lower80!).toFixed(1)}`)
      .join(' ');
  }, [forecastIndices, points, minY, maxY]);

  const splitIdx = useMemo(() => {
    if (props.mode === 'backtest') return null;
    return props.history.length - 1;
  }, [props]);

  const xTickIndices = useMemo(() => {
    if (points.length === 0) return [];
    const desired = 6;
    const step = Math.max(1, Math.floor((points.length - 1) / desired));
    const list: number[] = [];
    for (let i = 0; i < points.length; i += step) {
      list.push(i);
    }
    if (list[list.length - 1] !== points.length - 1) {
      list.push(points.length - 1);
    }
    return list;
  }, [points]);

  const activePoint = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative w-full select-none">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-3 text-xs text-slate-600">
        <div className="flex flex-wrap items-center gap-5">
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-slate-900 inline-block" />
            <span>{props.mode === 'backtest' ? 'Cours réel (jeu de test)' : 'Historique WMT (6 mois)'}</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-3 bg-rose-500/25 border border-rose-500 inline-block rounded-xs" />
            <span className="font-medium text-slate-800">Bande à 80 % (amplitude prévue)</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span
              className={`w-4 h-0.5 inline-block ${
                props.mode === 'forecast' ? 'border-t-2 border-dashed border-red-600' : 'bg-red-600'
              }`}
            />
            <span>
              {props.mode === 'forecast' ? 'Repère plat (dernier cours)' : 'Trajectoire centrale'}
            </span>
          </span>
        </div>

        {activePoint && (
          <div className="font-mono text-xs text-slate-900 bg-slate-100 px-2.5 py-1 rounded">
            <span>{formatDateFr(activePoint.date)}</span>
            {activePoint.actual !== undefined && (
              <span className="ml-3">Cours : ${activePoint.actual.toFixed(2)}</span>
            )}
            {activePoint.lower80 !== undefined && activePoint.upper80 !== undefined && (
              <span className="ml-3 text-rose-700 font-semibold">
                Bande 80 % : [${activePoint.lower80.toFixed(2)} – ${activePoint.upper80.toFixed(2)}]
              </span>
            )}
            {activePoint.central !== undefined && (
              <span className="ml-3 text-slate-600">
                Repère : ${activePoint.central.toFixed(2)}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="w-full overflow-hidden">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto cursor-crosshair block"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width;
            const clamped = Math.max(padL, Math.min(width - padR, relX));
            const ratio = (clamped - padL) / plotW;
            const idx = Math.round(ratio * (points.length - 1));
            setHoverIdx(Math.max(0, Math.min(points.length - 1, idx)));
          }}
        >
          {/* Grille horizontale */}
          {yTicks.map((tick) => {
            const y = yOf(tick);
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <text
                  x={padL - 10}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 text-[11px] font-mono"
                >
                  ${tick.toFixed(0)}
                </text>
              </g>
            );
          })}

          {/* Ticks temporels */}
          {xTickIndices.map((idx) => {
            const x = xOf(idx);
            const pt = points[idx];
            return (
              <g key={idx}>
                <line
                  x1={x}
                  y1={padT + plotH}
                  x2={x}
                  y2={padT + plotH + 5}
                  stroke="#CBD5E1"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={height - 14}
                  textAnchor="middle"
                  className="fill-slate-500 text-[11px] font-mono"
                >
                  {formatMonthFr(pt.date)}
                </text>
              </g>
            );
          })}

          {/* Séparateur passé / horizon 20j */}
          {splitIdx !== null && splitIdx > 0 && (
            <line
              x1={xOf(splitIdx)}
              y1={padT}
              x2={xOf(splitIdx)}
              y2={padT + plotH}
              stroke="#94A3B8"
              strokeWidth="1"
              strokeDasharray="4 4"
            />
          )}

          {/* Bande rose à 80 % */}
          {bandAreaPath && <path d={bandAreaPath} fill="rgba(244, 63, 94, 0.22)" />}
          {upperDashPath && (
            <path
              d={upperDashPath}
              fill="none"
              stroke="#E11D48"
              strokeWidth="1.4"
              strokeDasharray="3 3"
            />
          )}
          {lowerDashPath && (
            <path
              d={lowerDashPath}
              fill="none"
              stroke="#E11D48"
              strokeWidth="1.4"
              strokeDasharray="3 3"
            />
          )}

          {/* Historique / Réalité */}
          {actualPath && (
            <path
              d={actualPath}
              fill="none"
              stroke="#0F172A"
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )}

          {/* Repère central plat (dernier cours) / trajectoire centrale */}
          {centralPath && (
            <path
              d={centralPath}
              fill="none"
              stroke="#DC2626"
              strokeWidth={props.mode === 'forecast' ? '1.6' : '2.2'}
              strokeDasharray={props.mode === 'forecast' ? '5 4' : undefined}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )}

          {/* Réticule au survol */}
          {hoverIdx !== null && activePoint && (
            <g>
              <line
                x1={xOf(hoverIdx)}
                y1={padT}
                x2={xOf(hoverIdx)}
                y2={padT + plotH}
                stroke="#64748B"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              {activePoint.actual !== undefined && (
                <circle
                  cx={xOf(hoverIdx)}
                  cy={yOf(activePoint.actual)}
                  r="4"
                  fill="#0F172A"
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              )}
              {activePoint.central !== undefined && (
                <circle
                  cx={xOf(hoverIdx)}
                  cy={yOf(activePoint.central)}
                  r="4"
                  fill="#DC2626"
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              )}
            </g>
          )}
        </svg>
      </div>
    </div>
  );
}
