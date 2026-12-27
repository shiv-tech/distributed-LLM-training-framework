import { useEffect, useRef } from "react";
import * as ec from "echarts/core";
import { LineChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  MarkPointComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { fixed, memory, number, type Sample } from "./api";

ec.use([
  LineChart,
  GridComponent,
  TooltipComponent,
  MarkPointComponent,
  CanvasRenderer,
]);

export const orange = "#ec572c",
  teal = "#087f88",
  navy = "#4057ab";

export function Spark({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) return null;
  const hi = Math.max(...values),
    lo = Math.min(...values);
  const path = values
    .map((v, i) =>
      [
        (i * 74) / (values.length - 1),
        hi === lo ? 14 : 26 - ((v - lo) * 24) / (hi - lo),
      ].join(","),
    )
    .join(" ");
  return (
    <svg aria-hidden="true" viewBox="0 0 74 30" width="74" height="30">
      <polygon points={"0,30 " + path + " 74,30"} fill={color} opacity=".075" />
      <polyline
        points={path}
        fill="none"
        stroke={color}
        strokeWidth="1.65"
        strokeLinejoin="round"
      />
    </svg>
  );
}

type Series = {
  field: keyof Sample;
  name: string;
  color: string;
  dashed?: boolean;
};
export function LinePanel({
  rows,
  title,
  series,
  integer = false,
  bytes = false,
}: {
  rows: Sample[];
  title: string;
  series: Series[];
  integer?: boolean;
  bytes?: boolean;
}) {
  const node = useRef<HTMLDivElement>(null);
  const chart = useRef<ec.EChartsType | null>(null);
  useEffect(() => {
    if (!node.current) return;
    const instance = ec.init(node.current);
    chart.current = instance;
    const observer = new ResizeObserver(() => instance.resize());
    observer.observe(node.current);
    return () => {
      observer.disconnect();
      instance.dispose();
      chart.current = null;
    };
  }, []);
  useEffect(() => {
    const fmt = (v: number) =>
      bytes
        ? memory(v)
        : integer
          ? number(v)
          : fixed(v, v !== 0 && Math.abs(v) < 0.01 ? 6 : 3);
    chart.current?.setOption(
      {
        animation: false,
        textStyle: { fontFamily: "Inter Variable, sans-serif" },
        grid: { left: 10, right: 18, top: 14, bottom: 12, containLabel: true },
        tooltip: {
          trigger: "axis",
          confine: true,
          backgroundColor: "#142330",
          borderWidth: 0,
          padding: 11,
          textStyle: { fontSize: 12, color: "#f6f8fb" },
          valueFormatter: (value: number) => fmt(value),
          axisPointer: {
            lineStyle: { color: "#9da9b4", type: "dashed" },
            label: { formatter: "Step {value}" },
          },
        },
        xAxis: {
          type: "category",
          boundaryGap: false,
          data: rows.map((r) => r.step),
          axisLine: { lineStyle: { color: "#d5dce4" } },
          axisTick: { show: false },
          axisLabel: {
            color: "#6a7684",
            margin: 13,
            fontSize: 11,
            hideOverlap: true,
            showMaxLabel: true,
          },
        },
        yAxis: {
          type: "value",
          scale: true,
          minInterval: integer || bytes ? 1 : 0,
          splitNumber: 4,
          splitLine: { lineStyle: { color: "#e5e9ee", type: "dashed" } },
          axisLabel: {
            color: "#6a7684",
            fontSize: 11,
            margin: 12,
            formatter: (v: number) =>
              bytes
                ? memory(v)
                : integer
                  ? number(v)
                  : Math.abs(v) < 0.01 && v !== 0
                    ? v.toExponential(1)
                    : String(Number(v.toFixed(4))),
          },
        },
        series: series.map((s) => ({
          name: s.name,
          type: "line",
          showSymbol: rows.length < 2 || s.dashed,
          symbol: "circle",
          symbolSize: 6,
          data: rows.map((row) => row[s.field] ?? null),
          connectNulls: true,
          sampling: "lttb",
          lineStyle: {
            color: s.color,
            width: s.dashed ? 1.6 : 2.1,
            type: s.dashed ? "dashed" : "solid",
          },
          itemStyle: { color: s.color },
          areaStyle: s.dashed
            ? undefined
            : {
                color: new ec.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: s.color + "21" },
                  { offset: 1, color: s.color + "01" },
                ]),
              },
        })),
      },
      true,
    );
  }, [rows, series, integer, bytes]);
  return (
    <section className="panel chart">
      <div className="panel-head">
        <h3>{title}</h3>
        <div className="legend">
          {series.map((s) => (
            <span key={s.name}>
              <i style={{ background: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      </div>
      <div
        className="plot"
        ref={node}
        role="img"
        aria-label={title + " by training step"}
      />
      <div className="axis-caption">Training step</div>
    </section>
  );
}
