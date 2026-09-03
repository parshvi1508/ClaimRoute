export interface VerifyRequest {
  context: string;
  question: string;
  answer: string;
}

export interface EvidenceResponse {
  sent_id: number;
  start: number;
  end: number;
  text: string | null;
}

export interface ClaimResponse {
  claim_id: string;
  text: string;
  claim_type: string;
  status: string;
  confidence: number;
  verifier_used: string;
  evidence: EvidenceResponse[];
}

export interface SummaryResponse {
  n_claims: number;
  n_entailed: number;
  n_contradicted: number;
  n_not_in_context: number;
}

export interface CostResponse {
  api_calls: number;
  tokens_used: number;
  compute_ms: number;
  estimated_usd: number;
}

export interface VerifyResponse {
  sample_id: string;
  hallucinated: boolean;
  claims: ClaimResponse[];
  summary: SummaryResponse;
  cost: CostResponse;
  processing_time_ms: number;
}

export interface HealthResponse {
  status: string;
  models_loaded: Record<string, boolean>;
  version: string;
}

export interface BatchRequest {
  samples: VerifyRequest[];
}

export interface BatchResponse {
  results: VerifyResponse[];
  total_cost: CostResponse;
}
