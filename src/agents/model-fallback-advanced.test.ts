import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { runWithModelFallback } from "./model-fallback.js";
import { makeModelFallbackCfg } from "./test-helpers/model-fallback-config-fixture.js";

// Mock heavy/problematic dependencies
vi.mock("../plugins/provider-runtime.js", () => ({
  normalizeProviderModelIdWithPlugin: vi.fn(),
  buildProviderUnknownModelHintWithPlugin: vi.fn(),
  prepareProviderDynamicModel: vi.fn(),
  runProviderDynamicModel: vi.fn(),
  normalizeProviderResolvedModelWithPlugin: vi.fn(),
  normalizeProviderTransportWithPlugin: vi.fn(),
  normalizeProviderConfigWithPlugin: vi.fn(),
  resolveProviderConfigApiKeyWithPlugin: vi.fn(),
  prepareProviderExtraParams: vi.fn(),
  resolveProviderStreamFn: vi.fn(),
  wrapProviderStreamFn: vi.fn(),
  resolveProviderCapabilitiesWithPlugin: vi.fn(),
  prepareProviderRuntimeAuth: vi.fn(),
  resolveProviderUsageAuthWithPlugin: vi.fn(),
  resolveProviderUsageSnapshotWithPlugin: vi.fn(),
  formatProviderAuthProfileApiKeyWithPlugin: vi.fn(),
  refreshProviderOAuthCredentialWithPlugin: vi.fn(),
  buildProviderAuthDoctorHintWithPlugin: vi.fn(),
  resolveProviderCacheTtlEligibility: vi.fn(),
  resolveProviderBinaryThinking: vi.fn(),
  resolveProviderXHighThinking: vi.fn(),
  resolveProviderDefaultThinkingLevel: vi.fn(),
  resolveProviderModernModelRef: vi.fn(),
  buildProviderMissingAuthMessageWithPlugin: vi.fn(),
  resolveProviderSyntheticAuthWithPlugin: vi.fn(),
  resolveProviderBuiltInModelSuppression: vi.fn(),
  augmentModelCatalogWithProviderPlugins: vi.fn(),
}));

vi.mock("../plugin-sdk/google.js", () => ({
  normalizeGoogleModelId: (id: string) => id,
}));

vi.mock("../plugin-sdk/xai.js", () => ({
  normalizeXaiModelId: (id: string) => id,
}));

const makeCfg = makeModelFallbackCfg;

describe("Advanced Model Fallback Strategies", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(Math, "random").mockReturnValue(0.5); // Stable jitter (1.0 * baseDelayMs)
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("prioritizes local models before online models", async () => {
    const cfg = makeCfg({
      agents: {
        defaults: {
          model: {
            primary: "openai/gpt-4",
            fallbacks: ["ollama/llama3", "vllm/mistral", "anthropic/claude-3"],
          },
          models: {
            "ollama/llama3": { isOnline: false },
            "vllm/mistral": { isOnline: false },
            "openai/gpt-4": { isOnline: true },
            "anthropic/claude-3": { isOnline: true },
          },
        },
      },
    });

    const calls: string[] = [];
    const run = vi.fn().mockImplementation(async (provider, model) => {
      calls.push(`${provider}/${model}`);
      if (provider === "anthropic") return "ok";
      throw new Error("fail");
    });

    await runWithModelFallback({
      cfg,
      provider: "openai",
      model: "gpt-4",
      run,
    });

    // Should try local models (ollama, vllm) before online ones (openai, anthropic)
    expect(calls[0]).toBe("ollama/llama3");
    expect(calls[1]).toBe("vllm/mistral");
    expect(calls[2]).toBe("openai/gpt-4");
    expect(calls[3]).toBe("anthropic/claude-3");
  });

  it("sequential strategy respects baseDelayMs with jitter", async () => {
    const cfg = makeCfg({
      agents: {
        defaults: {
          model: {
            fallbackStrategy: "sequential",
            baseDelayMs: 1000,
            primary: "p1/m1",
            fallbacks: ["f1/m1"],
          },
          models: {
            "p1/m1": { isOnline: true },
            "f1/m1": { isOnline: true },
          },
        },
      },
    });

    const run = vi.fn().mockRejectedValueOnce(new Error("fail")).mockResolvedValueOnce("ok");

    const promise = runWithModelFallback({
      cfg,
      provider: "p1",
      model: "m1",
      run,
    });

    // First call happens immediately
    await vi.runAllTicks();
    expect(run).toHaveBeenCalledTimes(1);

    // Second call should be delayed. Math.random() is 0.5, so jitter is 1.0 * 1000ms.
    await vi.advanceTimersByTimeAsync(500);
    expect(run).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(600); // Total 1100ms
    expect(run).toHaveBeenCalledTimes(2);

    const result = await promise;
    expect(result.result).toBe("ok");
  });

  it("parallel strategy races online models", async () => {
    const cfg = makeCfg({
      agents: {
        defaults: {
          model: {
            fallbackStrategy: "parallel",
            primary: "p1/m1",
            fallbacks: ["f1/m1", "f2/m1"],
          },
          models: {
            "p1/m1": { isOnline: true },
            "f1/m1": { isOnline: true },
            "f2/m1": { isOnline: true },
          },
        },
      },
    });

    const run = vi.fn().mockImplementation(async (provider, model) => {
      if (provider === "f2") {
        await new Promise((resolve) => setTimeout(resolve, 100));
        return "fastest";
      }
      if (provider === "f1") {
        await new Promise((resolve) => setTimeout(resolve, 500));
        return "slow";
      }
      throw new Error("fail"); // p1 fails immediately
    });

    const promise = runWithModelFallback({
      cfg,
      provider: "p1",
      model: "m1",
      run,
    });

    // Advance enough for f2 to succeed
    await vi.advanceTimersByTimeAsync(200);

    const result = await promise;
    expect(result.result).toBe("fastest");
    expect(result.provider).toBe("f2");
  });

  it("alternating strategy cycles through models and respects costWeight", async () => {
    const cfg = makeCfg({
      agents: {
        defaults: {
          model: {
            fallbackStrategy: "alternating",
            primary: "m1/online",
            fallbacks: ["m2/online"],
          },
          models: {
            "m1/online": { isOnline: true, costWeight: 1 },
            "m2/online": { isOnline: true, costWeight: 10 },
          },
        },
      },
    });

    const run = vi.fn().mockResolvedValue("ok");

    // m1 (weight 1) vs m2 (weight 10)
    // pool: m1 x 10, m2 x 1
    // pool size 11. m1 has index 0-9, m2 has index 10 (after sorting)

    const results = [];
    for (let i = 0; i < 11; i++) {
      results.push(await runWithModelFallback({ cfg, provider: "m1", model: "online", run }));
    }

    const m1Count = results.filter((r) => r.provider === "m1").length;
    const m2Count = results.filter((r) => r.provider === "m2").length;

    expect(m1Count).toBe(10);
    expect(m2Count).toBe(1);
  });
});
