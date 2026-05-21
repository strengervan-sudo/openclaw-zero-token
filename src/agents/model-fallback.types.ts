import type { FailoverReason } from "./pi-embedded-helpers.js";

export type FallbackStrategy = "sequential" | "parallel" | "alternating";

export type ModelCandidate = {
  provider: string;
  model: string;
  isOnline?: boolean;
  /** Optional cost weight for the 'alternating' strategy (higher is more expensive). */
  costWeight?: number;
};

export type FallbackAttempt = {
  provider: string;
  model: string;
  error: string;
  reason?: FailoverReason;
  status?: number;
  code?: string;
  latencyMs?: number;
};

export interface CallAttemptResult<T> {
  success: boolean;
  result?: T;
  error?: unknown;
  latencyMs: number;
  provider: string;
  model: string;
}
