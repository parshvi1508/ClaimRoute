import { useCallback, useState } from "react";
import { verify } from "../lib/api";
import type { VerifyRequest, VerifyResponse } from "../lib/types";

export function useVerify() {
  const [data, setData] = useState<VerifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async (req: VerifyRequest) => {
    setLoading(true);
    setError(null);
    try {
      const result = await verify(req);
      setData(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  return { data, loading, error, run };
}
