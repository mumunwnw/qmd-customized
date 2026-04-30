/**
 * remote-llm.ts - Remote LLM backend for QMD
 *
 * Provides embedding and reranking via OpenAI-compatible APIs.
 * Supports any provider that implements:
 *   - POST /v1/embeddings (OpenAI, Azure, vLLM, Ollama, LiteLLM, etc.)
 *   - POST /v1/rerank (Cohere, Jina, vLLM, etc.)
 */

import type {
  EmbeddingResult,
  EmbedOptions,
  GenerateResult,
  GenerateOptions,
  ModelInfo,
  RerankResult,
  RerankDocument,
  RerankOptions,
  Queryable,
  LLM,
} from "./llm.js";

export interface RemoteLLMConfig {
  embed?: {
    apiBase: string;
    apiKey?: string;
    model: string;
    dimensions?: number;
  };
  rerank?: {
    apiBase: string;
    apiKey?: string;
    model: string;
  };
}

interface OpenAIEmbeddingResponse {
  data: Array<{ embedding: number[]; index: number }>;
  model: string;
  usage?: { prompt_tokens: number; total_tokens: number };
}

interface OpenAIEmbeddingRequest {
  model: string;
  input: string | string[];
  dimensions?: number;
  encoding_format?: string;
}

interface RerankResponse {
  results: Array<{ index: number; relevance_score: number; document?: { text: string } }>;
  model: string;
}

interface RerankRequest {
  model: string;
  query: string;
  documents: string[];
  top_n?: number;
  return_documents?: boolean;
}

export class RemoteLLM implements LLM {
  private embedConfig: RemoteLLMConfig["embed"];
  private rerankConfig: RemoteLLMConfig["rerank"];

  constructor(config: RemoteLLMConfig) {
    this.embedConfig = config.embed;
    this.rerankConfig = config.rerank;
  }

  get embedModelName(): string {
    return this.embedConfig?.model ?? "remote-embedding";
  }

  get rerankModelName(): string {
    return this.rerankConfig?.model ?? "remote-reranker";
  }

  hasEmbedding(): boolean {
    return !!this.embedConfig;
  }

  hasReranking(): boolean {
    return !!this.rerankConfig;
  }

  async embed(text: string, options: EmbedOptions = {}): Promise<EmbeddingResult | null> {
    if (!this.embedConfig) {
      throw new Error("Remote embedding not configured. Set QMD_EMBED_PROVIDER=local or configure models.embed in YAML.");
    }

    const { apiBase, apiKey, model, dimensions } = this.embedConfig;
    const url = `${apiBase.replace(/\/$/, "")}/embeddings`;

    const body: OpenAIEmbeddingRequest = {
      model,
      input: text,
      encoding_format: "float",
    };
    if (dimensions) {
      body.dimensions = dimensions;
    }

    try {
      const response = await this.fetchWithRetry<OpenAIEmbeddingResponse>(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify(body),
      });

      if (!response.data || response.data.length === 0) {
        console.error("Remote embedding returned no data");
        return null;
      }

      return {
        embedding: response.data[0]!.embedding,
        model: response.model ?? model,
      };
    } catch (error) {
      console.error("Remote embedding error:", error instanceof Error ? error.message : String(error));
      return null;
    }
  }

  async embedBatch(texts: string[], options: EmbedOptions = {}): Promise<(EmbeddingResult | null)[]> {
    if (!this.embedConfig) {
      throw new Error("Remote embedding not configured.");
    }

    const { apiBase, apiKey, model, dimensions } = this.embedConfig;
    const url = `${apiBase.replace(/\/$/, "")}/embeddings`;

    const body: OpenAIEmbeddingRequest = {
      model,
      input: texts,
      encoding_format: "float",
    };
    if (dimensions) {
      body.dimensions = dimensions;
    }

    try {
      const response = await this.fetchWithRetry<OpenAIEmbeddingResponse>(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify(body),
      });

      if (!response.data || response.data.length === 0) {
        return texts.map(() => null);
      }

      const sorted = [...response.data].sort((a, b) => a.index - b.index);
      return texts.map((_, i) => {
        const item = sorted[i];
        if (!item) return null;
        return {
          embedding: item.embedding,
          model: response.model ?? model,
        };
      });
    } catch (error) {
      console.error("Remote batch embedding error:", error instanceof Error ? error.message : String(error));
      return texts.map(() => null);
    }
  }

  async rerank(
    query: string,
    documents: RerankDocument[],
    options: RerankOptions = {}
  ): Promise<RerankResult> {
    if (!this.rerankConfig) {
      throw new Error("Remote reranking not configured. Set QMD_RERANK_PROVIDER=local or configure models.rerank in YAML.");
    }

    const { apiBase, apiKey, model } = this.rerankConfig;
    const url = `${apiBase.replace(/\/$/, "")}/rerank`;

    const docTexts = documents.map(d => d.text);

    const body: RerankRequest = {
      model,
      query,
      documents: docTexts,
      top_n: docTexts.length,
      return_documents: false,
    };

    try {
      const response = await this.fetchWithRetry<RerankResponse>(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify(body),
      });

      const results = response.results
        .map(r => ({
          file: documents[r.index]?.file ?? "",
          score: r.relevance_score,
          index: r.index,
        }))
        .sort((a, b) => b.score - a.score);

      return {
        results,
        model: response.model ?? model,
      };
    } catch (error) {
      console.warn("⚠ Remote rerank failed, falling back to zero scores:", error instanceof Error ? error.message : String(error));
      return {
        results: documents.map((doc, index) => ({ file: doc.file, score: 0, index })),
        model: model,
      };
    }
  }

  async modelExists(modelUri: string): Promise<ModelInfo> {
    return { name: modelUri, exists: true };
  }

  async generate(_prompt: string, _options?: GenerateOptions): Promise<GenerateResult | null> {
    throw new Error("Remote text generation is not supported. Generation requires a local GGUF model.");
  }

  async expandQuery(_query: string, _options?: { context?: string; includeLexical?: boolean }): Promise<Queryable[]> {
    throw new Error("Remote query expansion is not supported. Query expansion requires a local GGUF model.");
  }

  async dispose(): Promise<void> {}

  private static readonly REQUEST_TIMEOUT_MS = 30_000;

  private async fetchWithRetry<T>(
    url: string,
    init: RequestInit,
    maxRetries: number = 2
  ): Promise<T> {
    let lastError: Error | null = null;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const controller = new AbortController();
      const timeoutId = setTimeout(
        () => controller.abort(new Error(`Request timed out after ${RemoteLLM.REQUEST_TIMEOUT_MS / 1000}s`)),
        RemoteLLM.REQUEST_TIMEOUT_MS
      );
      timeoutId.unref();

      const mergedInit: RequestInit = {
        ...init,
        signal: init.signal
          ? AbortSignal.any([init.signal as AbortSignal, controller.signal])
          : controller.signal,
      };

      try {
        const resp = await fetch(url, mergedInit);

        clearTimeout(timeoutId);

        if (!resp.ok) {
          const body = await resp.text().catch(() => "");
          const msg = `API error ${resp.status}: ${body.slice(0, 500)}`;

          if (resp.status === 429 && attempt < maxRetries) {
            const retryAfter = resp.headers.get("retry-after");
            const delay = retryAfter ? parseInt(retryAfter, 10) * 1000 : (attempt + 1) * 1000;
            await new Promise(resolve => setTimeout(resolve, delay));
            lastError = new Error(msg);
            continue;
          }

          if (resp.status >= 500 && attempt < maxRetries) {
            await new Promise(resolve => setTimeout(resolve, (attempt + 1) * 1000));
            lastError = new Error(msg);
            continue;
          }

          throw new Error(msg);
        }

        return (await resp.json()) as T;
      } catch (error) {
        clearTimeout(timeoutId);
        lastError = error instanceof Error ? error : new Error(String(error));
        if (attempt < maxRetries && !lastError.message.startsWith("API error 4")) {
          await new Promise(resolve => setTimeout(resolve, (attempt + 1) * 1000));
          continue;
        }
        throw lastError;
      }
    }

    throw lastError ?? new Error("Unknown fetch error");
  }
}
