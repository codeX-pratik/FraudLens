"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

/**
 * Smooth count-up readout for numeric KPIs. Falls back cleanly for reduced motion.
 */
export function AnimatedNumber({
  value,
  decimals = 0,
  prefix = "",
  suffix = "",
  durationMs = 550,
}: {
  value: number | null | undefined;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  durationMs?: number;
}) {
  const [display, setDisplay] = React.useState<number>(value ?? 0);
  const prevRef = React.useRef<number>(0);

  React.useEffect(() => {
    if (value === null || value === undefined || Number.isNaN(value)) return;
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      const id = requestAnimationFrame(() => {
        setDisplay(value);
        prevRef.current = value;
      });
      return () => cancelAnimationFrame(id);
    }

    const start = prevRef.current;
    const diff = value - start;
    const t0 = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / durationMs);
      // easeOutCubic
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(start + diff * eased);
      if (p < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        prevRef.current = value;
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, durationMs]);

  if (value === null || value === undefined || Number.isNaN(value)) return <>—</>;
  return (
    <>
      {prefix}
      {new Intl.NumberFormat("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      }).format(display)}
      {suffix}
    </>
  );
}

/**
 * Crisp editorial segmented toggle control for filtering and metric switching.
 */
export function SegmentedTabs<T extends string>({
  options,
  value,
  onChange,
  className,
}: {
  options: Array<{ value: T; label: string; count?: number }>;
  value: T;
  onChange: (next: T) => void;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "inline-flex flex-wrap items-center gap-0.5 rounded-sm border border-[var(--border)] bg-[var(--surface)] p-0.5",
        className
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            onClick={() => onChange(opt.value)}
            className={cn(
              "px-2.5 py-1 text-[11px] font-medium rounded-[2px] transition-all duration-150 cursor-pointer",
              active
                ? "bg-white text-[var(--foreground)] shadow-[0_1px_1px_rgba(20,20,19,0.06)] border border-[var(--border)]"
                : "text-[var(--muted-foreground)] hover:text-[var(--foreground)] border border-transparent"
            )}
          >
            {opt.label}
            {opt.count !== undefined ? (
              <span className="ml-1 font-mono text-[10px] opacity-70">{opt.count}</span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}

/**
 * Horizontal editorial risk ruler showing score vs. risk-tier bands and decision threshold.
 */
export function RiskGauge({
  score,
  threshold,
  lowMax = 0.2,
  mediumMax = 0.5,
  highMax = 0.8,
  label = "Score position",
}: {
  score: number;
  threshold?: number;
  lowMax?: number;
  mediumMax?: number;
  highMax?: number;
  label?: string;
}) {
  const pct = Math.max(0, Math.min(100, score * 100));
  const thrPct = threshold !== undefined ? Math.max(0, Math.min(100, threshold * 100)) : null;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-[0.06em] text-[var(--muted-foreground)]">
        <span>{label}</span>
        <span>{pct.toFixed(1)}%</span>
      </div>
      <div className="relative h-3 w-full rounded-[2px] overflow-hidden flex border border-[var(--border)]">
        <div style={{ width: `${lowMax * 100}%` }} className="bg-[#d7eae2]" title={`LOW < ${(lowMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(mediumMax - lowMax) * 100}%` }} className="bg-[#f5ebd2]" title={`MEDIUM < ${(mediumMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(highMax - mediumMax) * 100}%` }} className="bg-[#f3d8b8]" title={`HIGH < ${(highMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(1 - highMax) * 100}%` }} className="bg-[#f2cbc7]" title={`CRITICAL >= ${(highMax * 100).toFixed(0)}%`} />

        {/* Threshold marker */}
        {thrPct !== null ? (
          <div
            style={{ left: `${thrPct}%` }}
            title={`Decision threshold: ${thrPct.toFixed(1)}%`}
            className="absolute top-0 bottom-0 w-[2px] bg-[#141413]/70 -translate-x-1/2 transition-all duration-300"
          />
        ) : null}

        {/* Active score pin */}
        <div
          style={{ left: `${pct}%` }}
          className="absolute top-0 bottom-0 w-[4px] bg-[var(--primary)] border border-white -translate-x-1/2 transition-all duration-500 ease-out shadow-sm"
        />
      </div>
      <div className="flex items-center justify-between text-[10px] font-mono text-[var(--muted-foreground)]">
        <span>0%</span>
        <span>LOW · {(lowMax * 100).toFixed(0)}%</span>
        <span>MED · {(mediumMax * 100).toFixed(0)}%</span>
        <span>HIGH · {(highMax * 100).toFixed(0)}%</span>
        <span>100%</span>
      </div>
    </div>
  );
}
