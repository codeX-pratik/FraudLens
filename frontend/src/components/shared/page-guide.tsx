"use client";

import * as React from "react";
import { ChevronDown, ChevronUp, HelpCircle, Lightbulb } from "lucide-react";

import { PAGE_GUIDES, type PageGuideKey } from "@/lib/page-guides";
import { cn } from "@/lib/utils";

export function PageGuide({
  pageKey,
  className,
}: {
  pageKey: PageGuideKey;
  className?: string;
}) {
  const guide = PAGE_GUIDES[pageKey];
  const storageKey = `fraudlens_guide_open_${pageKey}`;
  const [open, setOpen] = React.useState(false);

  React.useEffect(() => {
    const id = requestAnimationFrame(() => {
      try {
        if (localStorage.getItem(storageKey) === "1") setOpen(true);
      } catch {
        // ignore storage errors
      }
    });
    return () => cancelAnimationFrame(id);
  }, [storageKey]);

  const toggle = () => {
    setOpen((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(storageKey, next ? "1" : "0");
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  return (
    <div
      className={cn(
        "mb-5 rounded-md border border-[var(--border)] bg-[var(--surface)]/70 overflow-hidden",
        className
      )}
    >
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-3.5 py-2 text-left text-xs text-[var(--muted-foreground)] hover:text-[var(--foreground)] hover:bg-[var(--card)]/60 transition-colors cursor-pointer"
      >
        <span className="flex items-center gap-2 min-w-0">
          <HelpCircle className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          <span className="font-medium text-[var(--foreground)]">{guide.title}</span>
          <span className="hidden sm:inline truncate">— click to see what each part means</span>
        </span>
        {open ? (
          <ChevronUp className="h-3.5 w-3.5 shrink-0" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5 shrink-0" />
        )}
      </button>

      {open ? (
        <div className="border-t border-[var(--border)] bg-[var(--card)] p-4 space-y-3 animate-guide-expand">
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {guide.items.map((item) => (
              <div
                key={item.section}
                className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-3 space-y-1"
              >
                <div className="text-xs font-semibold text-[var(--foreground)]">{item.section}</div>
                <p className="text-[11px] leading-relaxed text-[var(--muted-foreground)]">
                  {item.meaning}
                </p>
                <p className="text-[11px] leading-relaxed text-emerald-400/90">
                  {item.howToUse}
                </p>
              </div>
            ))}
          </div>
          {guide.tip ? (
            <div className="flex items-start gap-2 rounded-md border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-2 text-[11px] text-amber-300">
              <Lightbulb className="h-3.5 w-3.5 shrink-0 mt-0.5" />
              <span>{guide.tip}</span>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
