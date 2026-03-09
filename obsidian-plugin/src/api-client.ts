import { requestUrl, type RequestUrlResponse } from "obsidian";

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

export interface GraphStatus {
  nodes: Record<string, number>;
  edges: Record<string, number>;
  total_nodes: number;
  total_edges: number;
}

export interface QueryResult {
  results: ScoredCandidate[];
  community_summaries: CommunitySummary[];
  mode: string;
}

export interface ScoredCandidate {
  node_id: string;
  score: number;
  properties: Record<string, unknown>;
}

export interface CommunitySummary {
  community_id: string;
  summary: string;
  score: number;
  key_members: string[];
}

export interface IngestResult {
  doc_chunks_created: number;
  entities_extracted: number;
  edges_created: number;
}

// ---------------------------------------------------------------------------
// API client using Obsidian's requestUrl
// ---------------------------------------------------------------------------

export class ApiClient {
  constructor(private baseUrl: string) {}

  setBaseUrl(url: string): void {
    this.baseUrl = url;
  }

  private async request<T>(
    path: string,
    method = "GET",
    body?: unknown
  ): Promise<T> {
    const resp: RequestUrlResponse = await requestUrl({
      url: `${this.baseUrl}${path}`,
      method,
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });

    if (resp.status >= 400) {
      const detail = resp.json?.detail || `API error: ${resp.status}`;
      throw new Error(detail);
    }

    return resp.json as T;
  }

  async getHealth(): Promise<{ status: string }> {
    return this.request("/health");
  }

  async getStatus(): Promise<GraphStatus> {
    return this.request("/status");
  }

  async query(
    queryText: string,
    mode?: string
  ): Promise<QueryResult> {
    return this.request("/query", "POST", {
      query_text: queryText,
      mode: mode || undefined,
    });
  }

  async ingest(filepath: string): Promise<IngestResult> {
    return this.request("/ingest", "POST", { filepath });
  }
}
