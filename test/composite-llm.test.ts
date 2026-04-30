/**
 * test/composite-llm.test.ts - Tests for CompositeLLM integration
 *
 * Tests the CompositeLLM that delegates embedding and reranking
 * to either local or remote backends based on configuration.
 *
 * Requires QMD_REMOTE_API_KEY environment variable to run remote tests.
 */

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { createLLM, CompositeLLM } from "../src/llm.js";

const API_KEY = process.env.QMD_REMOTE_API_KEY;
const SKIP_REMOTE_TESTS = !API_KEY;

describe("CompositeLLM - Local Only (no remote config)", () => {
  it("should create LlamaCpp when no remote config is provided", () => {
    // Clear any env vars that might trigger remote
    const originalEmbedProvider = process.env.QMD_EMBED_PROVIDER;
    const originalRerankProvider = process.env.QMD_RERANK_PROVIDER;
    delete process.env.QMD_EMBED_PROVIDER;
    delete process.env.QMD_RERANK_PROVIDER;

    const llm = createLLM();

    // Should be LlamaCpp, not CompositeLLM
    expect(llm.constructor.name).not.toBe("CompositeLLM");

    // Restore
    process.env.QMD_EMBED_PROVIDER = originalEmbedProvider;
    process.env.QMD_RERANK_PROVIDER = originalRerankProvider;
  });
});

const describeWithApiKey = SKIP_REMOTE_TESTS ? describe.skip : describe;

describeWithApiKey("CompositeLLM - Remote Embedding and Reranking", () => {
  beforeAll(() => {
    // Set environment variables for SiliconFlow
    process.env.QMD_EMBED_PROVIDER = "siliconflow";
    process.env.QMD_EMBED_API_KEY = API_KEY;
    process.env.QMD_RERANK_PROVIDER = "siliconflow";
    process.env.QMD_RERANK_API_KEY = API_KEY;
  });

  afterAll(() => {
    // Clean up environment variables
    delete process.env.QMD_EMBED_PROVIDER;
    delete process.env.QMD_EMBED_API_KEY;
    delete process.env.QMD_RERANK_PROVIDER;
    delete process.env.QMD_RERANK_API_KEY;
  });

  it("should create CompositeLLM with remote providers", () => {
    const llm = createLLM();

    expect(llm).toBeInstanceOf(CompositeLLM);
    expect(llm.constructor.name).toBe("CompositeLLM");
  });

  it("should use remote embedding via CompositeLLM", async () => {
    const llm = createLLM() as CompositeLLM;

    const result = await llm.embed("What is artificial intelligence?");

    expect(result).not.toBeNull();
    expect(result!.embedding.length).toBe(1024);
    expect(result!.model).toBe("BAAI/bge-m3");

    await llm.dispose();
  });

  it("should use remote reranking via CompositeLLM", async () => {
    const llm = createLLM() as CompositeLLM;

    const documents = [
      { file: "ai.md", text: "Artificial intelligence is transforming technology" },
      { file: "food.md", text: "Cooking recipes for dinner" },
    ];

    const result = await llm.rerank("AI technology", documents);

    expect(result.results).toHaveLength(2);
    // AI document should rank higher
    const firstResult = result.results[0] as NonNullable<typeof result.results[0]>;
    const secondResult = result.results[1] as NonNullable<typeof result.results[1]>;
    expect(firstResult.file).toBe("ai.md");
    expect(firstResult.score).toBeGreaterThan(secondResult.score);

    await llm.dispose();
  });

  it("should expose correct model names", () => {
    const llm = createLLM() as CompositeLLM;

    expect(llm.embedModelName).toBe("BAAI/bge-m3");
    expect(llm.rerankModelName).toBe("BAAI/bge-reranker-v2-m3");

    llm.dispose();
  });

  it("should not format embedding input for remote backend", () => {
    const llm = createLLM() as CompositeLLM;

    // Remote backends don't need special formatting
    expect(llm.shouldFormatEmbeddingInput).toBe(false);

    llm.dispose();
  });
});
