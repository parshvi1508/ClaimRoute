import type {
  BatchRequest,
  BatchResponse,
  HealthResponse,
  VerifyRequest,
  VerifyResponse,
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`API ${res.status}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export function verify(req: VerifyRequest): Promise<VerifyResponse> {
  return request("/verify", { method: "POST", body: JSON.stringify(req) });
}

export function verifyBatch(req: BatchRequest): Promise<BatchResponse> {
  return request("/batch", { method: "POST", body: JSON.stringify(req) });
}

export function getHealth(): Promise<HealthResponse> {
  return request("/health");
}
