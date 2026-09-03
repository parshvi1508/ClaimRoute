import { useHealth } from "../hooks/useHealth";
import { StatusDot } from "./StatusDot";

export function Header() {
  const { data, error } = useHealth();
  const ok = error ? false : data ? data.status === "ok" : null;

  return (
    <header className="flex items-center justify-between border-b border-gray-200 bg-white px-6 py-3">
      <div className="flex items-center gap-3">
        <h1 className="text-lg font-bold tracking-tight">ClaimRoute</h1>
        <span className="text-xs text-gray-500">Type-Routed Hallucination Detection</span>
      </div>
      <div className="flex items-center gap-2 text-sm text-gray-600">
        <StatusDot ok={ok} />
        <span>{ok === true ? "API Connected" : ok === false ? "API Offline" : "Checking..."}</span>
        {data && <span className="text-xs text-gray-400">v{data.version}</span>}
      </div>
    </header>
  );
}
