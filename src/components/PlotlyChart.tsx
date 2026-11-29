import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';
import type { Config, Data, Layout } from 'plotly.js-dist-min';

interface PlotlyChartProps {
  data: Data[];
  layout?: Partial<Layout>;
  config?: Partial<Config>;
  height?: number;
  className?: string;
}

const BASE_LAYOUT: Partial<Layout> = {
  paper_bgcolor: '#111827',
  plot_bgcolor: '#111827',
  font: {
    family: 'DM Sans, system-ui, sans-serif',
    color: '#CBD5E1',
    size: 12,
  },
  margin: { t: 28, r: 24, b: 40, l: 64 },
  hovermode: 'x unified',
  hoverlabel: {
    bgcolor: '#0F172A',
    bordercolor: '#334155',
    font: {
      family: 'JetBrains Mono, monospace',
      color: '#F8FAFC',
      size: 12,
    },
  },
  xaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.08)',
    linecolor: 'rgba(148, 163, 184, 0.16)',
    tickfont: { family: 'JetBrains Mono, monospace', size: 11, color: '#94A3B8' },
  },
  yaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.08)',
    linecolor: 'rgba(148, 163, 184, 0.16)',
    tickfont: { family: 'JetBrains Mono, monospace', size: 11, color: '#94A3B8' },
  },
  legend: {
    orientation: 'h',
    y: 1.06,
    x: 0,
    font: { size: 11, color: '#CBD5E1' },
    bgcolor: 'rgba(0,0,0,0)',
  },
};

export function PlotlyChart({
  data,
  layout = {},
  config = {},
  height = 400,
  className = '',
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout: Partial<Layout> = {
      ...BASE_LAYOUT,
      ...layout,
      height,
      autosize: true,
      xaxis: { ...BASE_LAYOUT.xaxis, ...(layout.xaxis ?? {}) },
      yaxis: { ...BASE_LAYOUT.yaxis, ...(layout.yaxis ?? {}) },
      margin: { ...BASE_LAYOUT.margin, ...(layout.margin ?? {}) },
      legend: { ...BASE_LAYOUT.legend, ...(layout.legend ?? {}) },
    };

    const mergedConfig: Partial<Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);

    const observer = new ResizeObserver(() => {
      if (el) {
        Plotly.Plots.resize(el);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout, config, height]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) {
        Plotly.purge(el);
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      style={{ minHeight: `${height}px` }}
      className={`w-full ${className}`}
    />
  );
}
