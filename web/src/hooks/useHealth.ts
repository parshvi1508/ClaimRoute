import { useCallback, useEffect, useState } from "react";
import { getHealth } from "../lib/api";
import type { HealthResponse } from "../lib/types";

export function useHealth(intervalMs = 30000) {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const poll = useCallback(async () => {
    try {
      const h = await getHealth();
      setData(h);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    poll();
    const id = setInterval(poll, intervalMs);
    return () => clearInterval(id);
  }, [poll, intervalMs]);

  return { data, error };
}
