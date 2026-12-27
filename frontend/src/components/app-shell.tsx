"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  Database,
  FileSpreadsheet,
  FlaskConical,
  Home,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Badge, Button } from "@/components/ui/primitives";
import { WelcomeGuideModal } from "@/components/shared/welcome-guide";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
  { href: "/detect", label: "Check Transaction", icon: ShieldAlert },
  { href: "/explain", label: "Explain (SHAP)", icon: Sparkles },
  { href: "/batch", label: "Batch CSV", icon: FileSpreadsheet },
  { href: "/laboratory", label: "Models", icon: FlaskConical },
  { href: "/dataset", label: "Dataset", icon: Database },
  { href: "/monitoring", label: "Monitoring", icon: Activity },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = React.useState(false);
  const [guideOpen, setGuideOpen] = React.useState(false);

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
      {/* Minimal dark sidebar */}
      <aside
        className={cn(
          "sticky top-0 h-screen shrink-0 border-r border-[var(--border)] bg-[var(--surface)] transition-all duration-150 flex flex-col",
          collapsed ? "w-16" : "w-52"
        )}
      >
        <div className="flex h-14 items-center border-b border-[var(--border)] px-3.5">
          <Link href="/" className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-400">
              <ShieldCheck className="h-4 w-4" />
            </div>
            {!collapsed ? (
              <span className="text-sm font-semibold tracking-tight text-[var(--foreground)]">
                FraudLens
              </span>
            ) : null}
          </Link>
        </div>

        <nav className="flex-1 space-y-1 p-2 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
            return (
              <Link
                key={item.href}
                href={item.href}
                title={collapsed ? item.label : undefined}
                className={cn(
                  "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors",
                  active
                    ? "bg-emerald-500/12 text-emerald-400 border border-emerald-500/25"
                    : "text-[var(--muted-foreground)] hover:bg-[var(--muted)] hover:text-[var(--foreground)] border border-transparent"
                )}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!collapsed ? <span className="truncate">{item.label}</span> : null}
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-[var(--border)] p-2 space-y-1">
          <Link
            href="/"
            className="flex items-center gap-2.5 rounded-md px-2.5 py-1.5 text-xs font-medium text-[var(--muted-foreground)] hover:bg-[var(--muted)] hover:text-[var(--foreground)]"
          >
            <Home className="h-4 w-4 shrink-0" />
            {!collapsed ? <span>Home</span> : null}
          </Link>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setCollapsed((c) => !c)}
            className="w-full justify-start h-8 px-2.5"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <>
                <PanelLeftClose className="h-4 w-4" />
                <span className="text-xs">Collapse</span>
              </>
            )}
          </Button>
        </div>
      </aside>

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-3 border-b border-[var(--border)] bg-[var(--background)]/90 px-6 backdrop-blur-md">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-2 text-xs">
              <span
                className={cn(
                  "h-2 w-2 rounded-full",
                  apiOnline ? "bg-emerald-400 animate-live-dot" : "bg-red-400"
                )}
              />
              <span className="text-[var(--muted-foreground)] hidden sm:inline">
                {apiOnline ? "Online" : "Offline"}
              </span>
            </div>
            {modelLoaded && health.data?.active_model_name ? (
              <Badge variant={health.data.is_unsupervised ? "warning" : "legit"}>
                {health.data.active_model_name}
              </Badge>
            ) : (
              <Badge variant="warning">No model</Badge>
            )}
          </div>

          <div className="flex items-center gap-2">
            <Button size="sm" variant="ghost" onClick={() => setGuideOpen(true)}>
              <BookOpen className="h-3.5 w-3.5 text-emerald-400" />
              <span className="hidden sm:inline">Guide</span>
            </Button>
            <Link href="/detect">
              <Button size="sm">Check Transaction</Button>
            </Link>
          </div>
        </header>

        <main key={pathname} className="mx-auto w-full max-w-[1320px] flex-1 p-6 animate-page-enter">
          {children}
        </main>
      </div>

      <WelcomeGuideModal open={guideOpen} onClose={() => setGuideOpen(false)} />
    </div>
  );
}
