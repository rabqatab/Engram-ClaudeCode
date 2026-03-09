/**
 * Typed API client for the Agentic Memory REST API.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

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

export interface ConversationResult {
  conversation_created: number;
  turns_created: number;
  edges_created: number;
}

export interface Suggestion {
  source_id: string;
  target_id: string;
  edge_type: string;
  confidence: number;
  reason: string;
  source_label: string;
  target_label: string;
}

export interface NodeDetails {
  node_id: string;
  labels: string[];
  properties: Record<string, unknown>;
  outgoing_relationships: Relationship[];
  incoming_relationships: Relationship[];
}

export interface Relationship {
  rel_type: string;
  target_id?: string;
  target_labels?: string[];
  source_id?: string;
  source_labels?: string[];
  rel_properties: Record<string, unknown>;
}

export interface CommunityDetails {
  id: string;
  summary: string;
  member_count: number;
  generated_at: string | null;
  members: CommunityMember[];
}

export interface CommunityMember {
  node_id: string;
  labels: string[];
  name: string;
}

// ---------------------------------------------------------------------------
// API client
// ---------------------------------------------------------------------------

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const body = await resp.json().catch(() => ({}));
    throw new Error(body.detail || `API error: ${resp.status}`);
  }
  return resp.json();
}

export async function getHealth(): Promise<{ status: string }> {
  return apiFetch("/health");
}

export async function getStatus(): Promise<GraphStatus> {
  return apiFetch("/status");
}

export async function postQuery(
  queryText: string,
  mode?: "LOCAL" | "GLOBAL" | "HYBRID"
): Promise<QueryResult> {
  return apiFetch("/query", {
    method: "POST",
    body: JSON.stringify({ query_text: queryText, mode }),
  });
}

export async function postIngest(filepath: string): Promise<IngestResult> {
  return apiFetch("/ingest", {
    method: "POST",
    body: JSON.stringify({ filepath }),
  });
}

export async function postRemember(params: {
  content: string;
  key: string;
  scope?: string;
  project?: string;
}): Promise<{ node_id: string }> {
  return apiFetch("/remember", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function postConversation(params: {
  session_id: string;
  turns: { role: string; content_summary: string }[];
  project?: string;
  summary?: string;
}): Promise<ConversationResult> {
  return apiFetch("/conversation", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function getSuggestions(
  maxAgeDays = 7,
  minEdges = 2
): Promise<{ suggestions: Suggestion[] }> {
  return apiFetch(
    `/suggestions?max_age_days=${maxAgeDays}&min_edges=${minEdges}`
  );
}

export async function postFeedback(params: {
  action: "edge_accepted" | "edge_rejected";
  source_id: string;
  target_id: string;
  reason?: string;
}): Promise<{ feedback_node_id: string }> {
  return apiFetch("/feedback", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function getNodeDetails(nodeId: string): Promise<NodeDetails> {
  return apiFetch(`/nodes/${encodeURIComponent(nodeId)}`);
}

export async function getCommunityDetails(
  communityId: string
): Promise<CommunityDetails> {
  return apiFetch(`/communities/${encodeURIComponent(communityId)}`);
}
