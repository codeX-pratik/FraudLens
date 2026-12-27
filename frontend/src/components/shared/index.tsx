import * as React from "react";
import { Badge, Card } from "@/components/ui/primitives";
import { cn } from "@/lib/utils";

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string;
  title: string;
  description: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between mb-6">
      <div>
        {eyebrow ? (
          <div className="text-[11px] font-medium uppercase tracking-[0.1em] text-emerald-400/90 mb-1">
            {eyebrow}
          </div>
        ) : null}
        <h1 className="text-2xl font-semibold tracking-tight text-[var(--foreground)]">
          {title}
        </h1>
        <p className="mt-1 text-xs text-[var(--muted-foreground)] max-w-2xl leading-relaxed">
          {description}
        </p>
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  sublabel,
  tone = "neutral",
  icon,
  className,
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: "neutral" | "legit" | "fraud" | "warning";
  icon?: React.ReactNode;
  className?: string;
}) {
  const valueColor = {
    neutral: "text-[var(--foreground)]",
    legit: "text-emerald-400",
    fraud: "text-red-400",
    warning: "text-amber-400",
  }[tone];

  return (
    <Card
      className={cn(
        "p-4 hover:border-[var(--border-strong)] hover:bg-[var(--card-hover)] transition-all duration-150",
        className
      )}
    >
      <div className="flex items-center justify-between text-[var(--muted-foreground)]">
        <span className="text-[11px] font-medium">{label}</span>
        {icon}
      </div>
      <div className={cn("mt-2 text-2xl font-semibold tabular-nums tracking-tight", valueColor)}>
        {value}
      </div>
      {sublabel ? (
        <p className="mt-1 text-[11px] text-[var(--muted-foreground)] leading-snug">{sublabel}</p>
      ) : null}
    </Card>
  );
}

export function RiskBadge({ category }: { category: string }) {
  const upper = category.toUpperCase();
  if (upper === "LOW" || upper === "NORMAL" || upper === "STABLE" || upper === "LEGITIMATE") {
    return <Badge variant="legit">{upper}</Badge>;
  }
  if (upper === "CRITICAL" || upper === "SEVERE" || upper === "SIGNIFICANT" || upper === "FRAUD" || upper === "ANOMALOUS") {
    return <Badge variant="fraud">{upper}</Badge>;
  }
  if (upper === "MEDIUM" || upper === "HIGH" || upper === "ELEVATED" || upper === "MODERATE") {
    return <Badge variant="warning">{upper}</Badge>;
  }
  return <Badge variant="neutral">{upper}</Badge>;
}

export { PageGuide } from "./page-guide";
export { Reveal } from "./reveal";
export { AnimatedNumber, RiskGauge, SegmentedTabs } from "./interactive";
export { WelcomeGuideModal } from "./welcome-guide";

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--surface)]/60 p-10 text-center">
      <h3 className="text-sm font-semibold text-[var(--foreground)]">{title}</h3>
      <p className="text-xs text-[var(--muted-foreground)] max-w-md leading-relaxed">{description}</p>
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  );
}
