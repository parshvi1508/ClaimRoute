import { cn } from "../lib/utils";

export function StatusDot({ ok }: { ok: boolean | null }) {
  return (
    <span
      className={cn(
        "inline-block h-2.5 w-2.5 rounded-full",
        ok === null && "bg-gray-400",
        ok === true && "bg-green-500",
        ok === false && "bg-red-500"
      )}
    />
  );
}
