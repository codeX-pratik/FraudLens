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
 * Clean dark segmented toggle control.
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
        "inline-flex flex-wrap items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--surface)] p-1",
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
              "px-2.5 py-1 text-[11px] font-medium rounded transition-all duration-150 cursor-pointer",
              active
                ? "bg-[var(--muted)] text-[var(--foreground)] border border-[var(--border-strong)] shadow-sm"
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
 * High-contrast dark risk ruler showing score vs. risk bands and decision threshold.
 */
export function RiskGauge({
  score,
  threshold,
  lowMax = 0.2,
  mediumMax = 0.5,
  highMax = 0.8,
  label = "Risk scale",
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
      <div className="flex items-center justify-between text-[11px] text-[var(--muted-foreground)]">
        <span>{label}</span>
        <span className="font-mono font-semibold text-[var(--foreground)]">{pct.toFixed(1)}%</span>
      </div>
      <div className="relative h-3 w-full rounded-full overflow-hidden flex border border-[var(--border)] bg-[var(--surface)]">
        <div style={{ width: `${lowMax * 100}%` }} className="bg-emerald-500/35" title={`LOW < ${(lowMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(mediumMax - lowMax) * 100}%` }} className="bg-amber-400/35" title={`MEDIUM < ${(mediumMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(highMax - mediumMax) * 100}%` }} className="bg-orange-500/40" title={`HIGH < ${(highMax * 100).toFixed(0)}%`} />
        <div style={{ width: `${(1 - highMax) * 100}%` }} className="bg-red-500/45" title={`CRITICAL >= ${(highMax * 100).toFixed(0)}%`} />

        {thrPct !== null ? (
          <div
            style={{ left: `${thrPct}%` }}
            title={`Threshold: ${thrPct.toFixed(1)}%`}
            className="absolute top-0 bottom-0 w-[2px] bg-white/80 -translate-x-1/2 transition-all duration-300"
          />
        ) : null}

        <div
          style={{ left: `${pct}%` }}
          className="absolute top-0 bottom-0 w-[6px] rounded-full bg-white -translate-x-1/2 transition-all duration-500 ease-out shadow-[0_0_8px_rgba(255,255,255,0.6)]"
        />
      </div>
      <div className="flex items-center justify-between text-[10px] font-mono text-[var(--muted-foreground)]">
        <span>0%</span>
        <span>LOW</span>
        <span>MED</span>
        <span>HIGH</span>
        <span>100%</span>
      </div>
    </div>
  );
}
