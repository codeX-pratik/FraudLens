"use client";

import * as React from "react";
import Link from "next/link";
import { ArrowRight, BookOpen, X } from "lucide-react";

import { Button } from "@/components/ui/primitives";
import { SegmentedTabs } from "@/components/shared/interactive";

type GuideTab = "purpose" | "tour" | "terms";

const TOUR_STEPS = [
  {
    num: "01",
    title: "Explore the dataset",
    href: "/dataset",
    action: "Open",
    desc: "See 284,807 transactions where only 0.17% are fraud. Inspect duplicates and correlations.",
  },
  {
    num: "02",
    title: "Test a transaction",
    href: "/detect",
    action: "Open",
    desc: "Click a preset (Legitimate / Borderline / Fraud) and slide V14 to watch the risk score move live.",
  },
  {
    num: "03",
    title: "See why it was flagged",
    href: "/explain",
    action: "Open",
    desc: "Click any SHAP bar to see which features pushed risk higher (red) or lower (green).",
  },
  {
    num: "04",
    title: "Compare all 5 models",
    href: "/laboratory",
    action: "Open",
    desc: "Rank models by Average Precision (AP) and drag the threshold slider to update the confusion matrix.",
  },
  {
    num: "05",
    title: "Score a CSV & check drift",
    href: "/batch",
    action: "Open",
    desc: "Download the 60-row Sample CSV, upload it to score in bulk, and inspect PSI/KS drift.",
  },
];

const GLOSSARY = [
  {
    term: "Average Precision (AP)",
    meaning: "Headline metric for rare fraud. Measures precision across recalls without being fooled by 99.8% legitimate rows.",
  },
  {
    term: "PR-AUC (Trapezoidal)",
    meaning: "Area under the PR curve using straight lines — can look higher than AP on simpler models like Decision Tree.",
  },
  {
    term: "Calibrated Probability",
    meaning: "Platt scaling adjusts scores so '70% risk' genuinely corresponds to ~70% fraud likelihood.",
  },
  {
    term: "SHAP Contribution",
    meaning: "Shows how each feature moved the model score up (red) or down (green). Does not prove causation.",
  },
  {
    term: "Anomaly Score",
    meaning: "Isolation Forest ignores labels during training and only scores how unusual a transaction looks.",
  },
  {
    term: "PSI & KS Drift",
    meaning: "Compares incoming data against the training set to warn early when spending patterns shift.",
  },
];

export function WelcomeGuideModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [tab, setTab] = React.useState<GuideTab>("purpose");

  React.useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="FraudLens Guide"
    >
      <div
        className="w-full max-w-xl max-h-[85vh] overflow-hidden rounded-lg border border-[var(--border-strong)] bg-[var(--card)] shadow-2xl flex flex-col animate-page-enter"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-4 border-b border-[var(--border)] bg-[var(--surface)] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-4 w-4 text-emerald-400" />
            <h2 className="text-base font-semibold text-[var(--foreground)]">Quick Guide</h2>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close guide">
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="border-b border-[var(--border)] px-5 py-2.5 bg-[var(--background)]/50">
          <SegmentedTabs
            value={tab}
            onChange={setTab}
            options={[
              { value: "purpose", label: "Purpose" },
              { value: "tour", label: "5-Step Tour" },
              { value: "terms", label: "Key Terms" },
            ]}
          />
        </div>

        <div className="flex-1 overflow-y-auto p-5 text-[13px] leading-relaxed">
          {tab === "purpose" ? (
            <div className="space-y-4">
              <p className="text-[var(--foreground)]">
                <strong>FraudLens</strong> detects credit card fraud using real machine learning and
                explains <strong>why</strong> each transaction was flagged — no black-box scores, no
                fake numbers.
              </p>
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3.5 text-xs text-[var(--muted-foreground)]">
                Only <strong className="text-red-400">492 of 284,807 transactions (0.17%)</strong>{" "}
                are fraud. Normal accuracy hits 99.8% just by guessing &ldquo;safe&rdquo; every time.
                FraudLens focuses on honest metrics (AP), calibration, SHAP explanations, and drift.
              </div>
              <div className="flex justify-end">
                <Button size="sm" onClick={() => setTab("tour")}>
                  Take the 5-step tour
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>
          ) : tab === "tour" ? (
            <div className="divide-y divide-[var(--border)]">
              {TOUR_STEPS.map((step) => (
                <div key={step.num} className="flex items-center justify-between gap-4 py-3 first:pt-0 last:pb-0">
                  <div className="flex gap-3">
                    <span className="font-mono text-xs text-emerald-400 pt-0.5">{step.num}</span>
                    <div>
                      <div className="text-xs font-semibold text-[var(--foreground)]">{step.title}</div>
                      <p className="text-[11px] text-[var(--muted-foreground)] mt-0.5">{step.desc}</p>
                    </div>
                  </div>
                  <Link href={step.href} onClick={onClose} className="shrink-0">
                    <Button size="sm" variant="outline">
                      {step.action}
                      <ArrowRight className="h-3 w-3" />
                    </Button>
                  </Link>
                </div>
              ))}
            </div>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2">
              {GLOSSARY.map((item) => (
                <div key={item.term} className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3 space-y-1">
                  <div className="text-xs font-semibold text-[var(--foreground)]">{item.term}</div>
                  <p className="text-[11px] text-[var(--muted-foreground)] leading-relaxed">{item.meaning}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
