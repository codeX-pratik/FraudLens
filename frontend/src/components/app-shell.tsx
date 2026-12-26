"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Database,
  FileSpreadsheet,
  FlaskConical,
  Home,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  ShieldAlert,
  Sparkles,
} from "lucide-react";

import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Badge, Button } from "@/components/ui/primitives";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
  { href: "/dataset", label: "Dataset Explorer", icon: Database },
  { href: "/detect", label: "Fraud Detection", icon: ShieldAlert },
  { href: "/batch", label: "Batch Prediction", icon: FileSpreadsheet },
  { href: "/explain", label: "Explainable AI", icon: Sparkles },
  { href: "/laboratory", label: "Model Laboratory", icon: FlaskConical },
  { href: "/monitoring", label: "Model Monitoring", icon: Activity },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = React.useState(false);

  const isLanding = pathname === "/";

  const health = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 15_000,
    enabled: !isLanding,
  });

  if (isLanding) {
    return <>{children}</>;
  }

  const apiOnline = health.isSuccess && health.data.status === "ok";
  const modelLoaded = Boolean(health.data?.model_loaded);

  return (
    <div className="flex min-h-screen bg-[var(--background)] text-[var(--foreground)]">
      {/* Sidebar */}
      <aside
        className={cn(
          "sticky top-0 h-screen shrink-0 border-r border-[var(--border)] bg-[var(--surface)] transition-all duration-150 flex flex-col",
          collapsed ? "w-14" : "w-56"
        )}
      >
        <div className="flex h-14 items-center border-b border-[var(--border)] px-3.5">
          <Link href="/" className="flex items-center gap-2 overflow-hidden">
            <span className="inline-block h-2 w-2 rounded-full bg-[var(--primary)] shrink-0" />
            {!collapsed ? (
              <div className="min-w-0">
                <div className="font-display text-lg leading-none tracking-tight text-[var(--foreground)]">
                  FraudLens
                </div>
                <div className="text-[10px] text-[var(--muted-foreground)] mt-0.5 truncate">
                  Risk Workbench
                </div>
              </div>
            ) : null}
          </Link>
        </div>

        <nav className="flex-1 space-y-0.5 p-2 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
            return (
              <Link
                key={item.href}
                href={item.href}
                title={collapsed ? item.label : undefined}
                className={cn(
                  "flex items-center gap-2.5 rounded-sm px-2.5 py-2 text-[12px] font-medium transition-colors border",
                  active
                    ? "bg-white text-[var(--foreground)] border-[var(--border)] shadow-[0_1px_1px_rgba(0,0,0,0.02)]"
                    : "text-[var(--muted-foreground)] hover:bg-[var(--muted)]/70 hover:text-[var(--foreground)] border-transparent"
                )}
              >
                <Icon
                  className={cn(
                    "h-3.5 w-3.5 shrink-0",
                    active ? "text-[var(--primary)]" : "text-[var(--muted-foreground)]"
                  )}
                />
                {!collapsed ? <span className="truncate">{item.label}</span> : null}
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-[var(--border)] p-2 space-y-1">
          <Link
            href="/"
            className="flex items-center gap-2.5 rounded-sm px-2.5 py-1.5 text-[11px] font-medium text-[var(--muted-foreground)] hover:bg-[var(--muted)]/70 hover:text-[var(--foreground)]"
          >
            <Home className="h-3.5 w-3.5 shrink-0" />
            {!collapsed ? <span>Landing Page</span> : null}
          </Link>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setCollapsed((c) => !c)}
            className="w-full justify-start text-[var(--muted-foreground)] h-8 px-2.5"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-3.5 w-3.5" />
            ) : (
              <>
                <PanelLeftClose className="h-3.5 w-3.5" />
                <span className="text-[11px]">Collapse</span>
              </>
            )}
          </Button>
        </div>
      </aside>

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-3 border-b border-[var(--border)] bg-[var(--background)]/95 px-6 backdrop-blur-sm">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-1.5 text-xs">
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  apiOnline ? "bg-[var(--legit)] animate-live-dot" : "bg-[var(--fraud)]"
                )}
              />
              <span className="text-[var(--muted-foreground)] hidden sm:inline">
                {apiOnline ? "Backend online" : "Backend offline"}
              </span>
            </div>
            {modelLoaded && health.data?.active_model_name ? (
              <Badge variant={health.data.is_unsupervised ? "warning" : "legit"}>
                Model: {health.data.active_model_name}
              </Badge>
            ) : (
              <Badge variant="warning">No model loaded</Badge>
            )}
            {health.data?.dataset_preview_only ? (
              <Badge variant="outline">Preview sample</Badge>
            ) : null}
          </div>

          <Link href="/detect">
            <Button size="sm" variant="outline">
              New check
            </Button>
          </Link>
        </header>

        <main key={pathname} className="mx-auto w-full max-w-[1380px] flex-1 p-6 animate-page-enter">
          {children}
        </main>
      </div>
    </div>
  );
}
