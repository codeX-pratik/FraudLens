/** Shared high-contrast dark tooltip & cursor styles for all Recharts graphs. */
export const DARK_TOOLTIP_PROPS = {
  contentStyle: {
    backgroundColor: "#0f1318",
    borderColor: "#3e4a5c",
    borderWidth: 1,
    borderStyle: "solid" as const,
    borderRadius: 8,
    color: "#f8fafc",
    fontSize: 12,
    padding: "10px 12px",
    boxShadow: "0 12px 28px rgba(0, 0, 0, 0.55)",
  },
  labelStyle: {
    color: "#f8fafc",
    fontWeight: 600,
    marginBottom: 4,
  },
  itemStyle: {
    color: "#e2e8f0",
    padding: "1px 0",
  },
  cursor: { fill: "rgba(148, 163, 184, 0.10)" },
};

export const DARK_LINE_TOOLTIP_PROPS = {
  ...DARK_TOOLTIP_PROPS,
  cursor: { stroke: "#475569", strokeWidth: 1, strokeDasharray: "4 4" },
};
