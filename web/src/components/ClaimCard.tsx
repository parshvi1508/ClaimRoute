import type { ClaimResponse } from "../lib/types";
import { cn, STATUS_COLORS, STATUS_ICONS } from "../lib/utils";
import { TypeBadge } from "./TypeBadge";

export function ClaimCard({ claim }: { claim: ClaimResponse }) {
  const statusColor = STATUS_COLORS[claim.status] || "text-gray-600";
  const icon = STATUS_ICONS[claim.status] || "·";

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4">
      <div className="mb-2 flex items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className={cn("text-lg font-bold", statusColor)}>{icon}</span>
          <TypeBadge type={claim.claim_type} />
        </div>
        <div className="flex items-center gap-2 text-xs text-gray-500">
          <span>via {claim.verifier_used}</span>
          <span>{Math.round(claim.confidence * 100)}%</span>
        </div>
      </div>
      <p className="text-sm text-gray-800">{claim.text}</p>
      {claim.evidence.length > 0 && (
        <div className="mt-2 border-t border-gray-100 pt-2">
          <p className="mb-1 text-xs font-medium text-gray-500">Evidence</p>
          {claim.evidence.map((e, i) => (
            <p key={i} className="text-xs text-gray-600 italic">
              {e.text || `Sentence ${e.sent_id}`}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}
