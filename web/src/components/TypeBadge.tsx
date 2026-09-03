import { cn, TYPE_COLORS } from "../lib/utils";

export function TypeBadge({ type }: { type: string }) {
  const colors = TYPE_COLORS[type] || TYPE_COLORS.other;
  return (
    <span className={cn("inline-block rounded-full px-2.5 py-0.5 text-xs font-medium", colors)}>
      {type}
    </span>
  );
}
