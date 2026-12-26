"use client";

import * as React from "react";
import { BookOpen, ChevronDown, ChevronUp, Lightbulb } from "lucide-react";

import { PAGE_GUIDES, type PageGuideKey } from "@/lib/page-guides";
import { cn } from "@/lib/utils";
import { Badge, Card } from "@/components/ui/primitives";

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
    <Card className={cn("mb-5 bg-[var(--surface)]/70 overflow-hidden", className)}>
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors hover:bg-[var(--muted)]/70 cursor-pointer"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <BookOpen className="h-3.5 w-3.5 shrink-0 text-[var(--primary)]" />
          <div className="min-w-0">
            <span className="text-xs font-semibold text-[var(--foreground)]">
              {guide.title}
            </span>
            <span className="hidden md:inline text-xs text-[var(--muted-foreground)] ml-2">
              — {guide.summary}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Badge variant="outline">{open ? "Hide" : `${guide.items.length} parts`}</Badge>
          {open ? (
            <ChevronUp className="h-3.5 w-3.5 text-[var(--muted-foreground)]" />
          ) : (
            <ChevronDown className="h-3.5 w-3.5 text-[var(--muted-foreground)]" />
          )}
        </div>
      </button>

      {open ? (
        <div className="border-t border-[var(--border)] bg-white p-4 space-y-4 animate-guide-expand">
          <p className="text-xs text-[var(--muted-foreground)] md:hidden">{guide.summary}</p>
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {guide.items.map((item) => (
              <div
                key={item.section}
                className="rounded-sm border border-[var(--border)] bg-[var(--background)] p-3 space-y-1.5"
              >
                <div className="text-xs font-semibold text-[var(--foreground)]">
                  {item.section}
                </div>
                <p className="text-[11px] leading-relaxed text-[var(--muted-foreground)]">
                  <span className="font-medium text-[var(--foreground)]">What it shows: </span>
                  {item.meaning}
                </p>
                <p className="text-[11px] leading-relaxed text-[var(--muted-foreground)]">
                  <span className="font-medium text-[var(--primary)]">How to use: </span>
                  {item.howToUse}
                </p>
              </div>
            ))}
          </div>
          {guide.tip ? (
            <div className="flex items-start gap-2 rounded-sm border border-[var(--warning-border)] bg-[var(--warning-soft)] px-3 py-2 text-[11px] text-[var(--warning)]">
              <Lightbulb className="h-3.5 w-3.5 shrink-0 mt-0.5" />
              <span>
                <strong>Tip:</strong> {guide.tip}
              </span>
            </div>
          ) : null}
        </div>
      ) : null}
    </Card>
  );
}
