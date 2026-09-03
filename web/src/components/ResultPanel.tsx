import type { VerifyResponse } from "../lib/types";
import { ClaimCard } from "./ClaimCard";

export function ResultPanel({ result }: { result: VerifyResponse }) {
  const s = result.summary;
  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-gray-200 bg-white p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-gray-700">Verification Result</h2>
          <span
            className={`rounded-full px-3 py-1 text-xs font-medium ${
              result.hallucinated
                ? "bg-red-100 text-red-800"
                : "bg-green-100 text-green-800"
            }`}
          >
            {result.hallucinated ? "Hallucination Detected" : "Faithful"}
          </span>
        </div>
        <div className="grid grid-cols-4 gap-3 text-center text-xs">
          <div>
            <div className="text-lg font-bold text-gray-900">{s.n_claims}</div>
            <div className="text-gray-500">Claims</div>
          </div>
          <div>
            <div className="text-lg font-bold text-green-600">{s.n_entailed}</div>
            <div className="text-gray-500">Entailed</div>
          </div>
          <div>
            <div className="text-lg font-bold text-red-600">{s.n_contradicted}</div>
            <div className="text-gray-500">Contradicted</div>
          </div>
          <div>
            <div className="text-lg font-bold text-yellow-600">{s.n_not_in_context}</div>
            <div className="text-gray-500">Missing</div>
          </div>
        </div>
        <div className="mt-3 flex justify-between text-xs text-gray-400">
          <span>{Math.round(result.processing_time_ms)}ms</span>
          <span>{result.cost.api_calls} API calls</span>
          <span>${result.cost.estimated_usd.toFixed(4)}</span>
        </div>
      </div>
      <div className="space-y-3">
        {result.claims.map((c) => (
          <ClaimCard key={c.claim_id} claim={c} />
        ))}
      </div>
    </div>
  );
}
