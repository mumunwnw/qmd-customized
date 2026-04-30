/**
 * test/remote-api.test.ts - Tests for RemoteLLM with SiliconFlow provider
 *
 * Tests the remote API functionality for embedding and reranking
 * using SiliconFlow's OpenAI-compatible API.
 *
 * Requires QMD_REMOTE_API_KEY environment variable to run.
 * Skip if API key is not available.
 */

import { describe, it, expect, beforeAll } from "vitest";
import { RemoteLLM } from "../src/remote-llm.js";

const API_KEY = process.env.QMD_REMOTE_API_KEY;
const SKIP_TESTS = !API_KEY;

const describeWithApiKey = SKIP_TESTS ? describe.skip : describe;

describeWithApiKey("RemoteLLM - SiliconFlow Provider", () => {
  let remoteLLM: RemoteLLM;

  beforeAll(() => {
    remoteLLM = new RemoteLLM({
      embed: {
        apiBase: "https://api.siliconflow.cn/v1",
        apiKey: API_KEY,
        model: "BAAI/bge-m3",
        dimensions: 1024,
      },
      rerank: {
        apiBase: "https://api.siliconflow.cn/v1",
        apiKey: API_KEY,
        model: "BAAI/bge-reranker-v2-m3",
      },
    });
  });

  describe("embedding", () => {
    it("should embed a single text", async () => {
      const result = await remoteLLM.embed("Hello, world! This is a test query.");

      expect(result).not.toBeNull();
      expect(result!.embedding).toBeDefined();
      expect(result!.embedding.length).toBe(1024);
      expect(result!.model).toBe("BAAI/bge-m3");
    });

    it("should embed a batch of texts", async () => {
      const texts = [
        "First document about programming",
        "Second document about cooking",
        "Third document about travel",
      ];

      const results = await remoteLLM.embedBatch(texts);

      expect(results).toHaveLength(3);
      results.forEach((r, i) => {
        expect(r).not.toBeNull();
        expect(r!.embedding.length).toBe(1024);
      });
    });

    it("should handle empty text array in batch", async () => {
      const results = await remoteLLM.embedBatch([]);
      expect(results).toEqual([]);
    });

    it("should report embedding capability", () => {
      expect(remoteLLM.hasEmbedding()).toBe(true);
    });
  });

  describe("reranking", () => {
    it("should rerank documents by relevance", async () => {
      const documents = [
        { file: "doc1.md", text: "This document is about machine learning and AI" },
        { file: "doc2.md", text: "This document is about cooking recipes" },
        { file: "doc3.md", text: "This document is about deep learning neural networks" },
      ];

      const result = await remoteLLM.rerank("What is machine learning?", documents);

      expect(result.model).toBe("BAAI/bge-reranker-v2-m3");
      expect(result.results).toHaveLength(3);

      // Machine learning document should rank highest
      expect(result.results[0].file).toBe("doc1.md");
      expect(result.results[0].score).toBeGreaterThan(0);

      // All results should have non-negative scores
      result.results.forEach(r => {
        expect(r.score).toBeGreaterThanOrEqual(0);
      });
    });

    it("should handle single document rerank", async () => {
      const documents = [
        { file: "single.md", text: "A single document about AI" },
      ];

      const result = await remoteLLM.rerank("artificial intelligence", documents);

      expect(result.results).toHaveLength(1);
      expect(result.results[0].file).toBe("single.md");
    });

    it("should report reranking capability", () => {
      expect(remoteLLM.hasReranking()).toBe(true);
    });
  });

  describe("unsupported operations", () => {
    it("should throw error for text generation", async () => {
      await expect(remoteLLM.generate("Test prompt")).rejects.toThrow(
        "Remote text generation is not supported"
      );
    });

    it("should throw error for query expansion", async () => {
      await expect(remoteLLM.expandQuery("Test query")).rejects.toThrow(
        "Remote query expansion is not supported"
      );
    });
  });

  describe("model info", () => {
    it("should return model exists info", async () => {
      const info = await remoteLLM.modelExists("BAAI/bge-m3");
      expect(info.name).toBe("BAAI/bge-m3");
      expect(info.exists).toBe(true);
    });
  });

  describe("dispose", () => {
    it("should dispose without error", async () => {
      await expect(remoteLLM.dispose()).resolves.not.toThrow();
    });
  });
});

describe("RemoteLLM - Configuration Validation", () => {
  it("should not have embedding when not configured", () => {
    const llm = new RemoteLLM({});
    expect(llm.hasEmbedding()).toBe(false);
  });

  it("should not have reranking when not configured", () => {
    const llm = new RemoteLLM({});
    expect(llm.hasReranking()).toBe(false);
  });

  it("should throw error when embedding is called without config", async () => {
    const llm = new RemoteLLM({});
    await expect(llm.embed("test")).rejects.toThrow("Remote embedding not configured");
  });

  it("should throw error when rerank is called without config", async () => {
    const llm = new RemoteLLM({});
    const docs = [{ file: "test.md", text: "test" }];
    await expect(llm.rerank("query", docs)).rejects.toThrow("Remote reranking not configured");
  });
});
