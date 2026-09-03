export function cn(...classes: (string | false | null | undefined)[]): string {
  return classes.filter(Boolean).join(" ");
}

export const TYPE_COLORS: Record<string, string> = {
  factual: "bg-blue-100 text-blue-800",
  numeric: "bg-purple-100 text-purple-800",
  temporal: "bg-orange-100 text-orange-800",
  comparison: "bg-green-100 text-green-800",
  entity: "bg-cyan-100 text-cyan-800",
  other: "bg-gray-100 text-gray-800",
};

export const STATUS_COLORS: Record<string, string> = {
  entailed: "text-green-700",
  contradicted: "text-red-700",
  not_in_context: "text-yellow-700",
};

export const STATUS_ICONS: Record<string, string> = {
  entailed: "✓",
  contradicted: "✗",
  not_in_context: "?",
};
