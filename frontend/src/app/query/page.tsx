"use client";

import { useState } from "react";
import Link from "next/link";
import { postQuery, type QueryResult } from "@/lib/api";

export default function QueryPage() {
  const [queryText, setQueryText] = useState("");
  const [mode, setMode] = useState<"LOCAL" | "GLOBAL" | "HYBRID" | "">("");
  const [result, setResult] = useState<QueryResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!queryText.trim()) return;

    try {
      setLoading(true);
      setError(null);
      const data = await postQuery(
        queryText,
        mode || undefined
      );
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-900 mb-6">Query</h2>

      <form onSubmit={handleSubmit} className="mb-6">
        <div className="flex gap-3">
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Enter your query..."
            className="flex-1 px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 text-gray-900"
          />
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as typeof mode)}
            className="px-3 py-2 border border-gray-300 rounded-lg text-gray-700"
          >
            <option value="">Auto</option>
            <option value="LOCAL">Local</option>
            <option value="GLOBAL">Global</option>
            <option value="HYBRID">Hybrid</option>
          </select>
          <button
            type="submit"
            disabled={loading}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50"
          >
            {loading ? "Searching..." : "Search"}
          </button>
        </div>
      </form>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded p-4 text-red-700 mb-4">
          {error}
        </div>
      )}

      {result && (
        <div>
          <p className="text-sm text-gray-500 mb-4">
            Mode: <span className="font-mono">{result.mode}</span>
          </p>

          {/* Scored candidates */}
          {result.results.length > 0 && (
            <div className="mb-6">
              <h3 className="font-semibold text-gray-700 mb-3">Results</h3>
              <div className="space-y-3">
                {result.results.map((r, i) => (
                  <div
                    key={r.node_id}
                    className="bg-white rounded-lg shadow p-4"
                  >
                    <div className="flex justify-between items-start mb-2">
                      <Link
                        href={`/nodes/${encodeURIComponent(r.node_id)}`}
                        className="text-blue-600 hover:underline font-mono text-sm"
                      >
                        {r.node_id}
                      </Link>
                      <span className="text-sm font-mono bg-gray-100 px-2 py-0.5 rounded">
                        {r.score.toFixed(3)}
                      </span>
                    </div>
                    <div className="text-sm text-gray-600">
                      {Object.entries(r.properties)
                        .filter(([k]) => k !== "embedding")
                        .map(([k, v]) => (
                          <div key={k}>
                            <span className="font-medium">{k}:</span>{" "}
                            {String(v).substring(0, 200)}
                          </div>
                        ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Community summaries */}
          {result.community_summaries.length > 0 && (
            <div>
              <h3 className="font-semibold text-gray-700 mb-3">
                Community Summaries
              </h3>
              <div className="space-y-3">
                {result.community_summaries.map((cs) => (
                  <div
                    key={cs.community_id}
                    className="bg-white rounded-lg shadow p-4"
                  >
                    <div className="flex justify-between items-start mb-2">
                      <Link
                        href={`/communities/${encodeURIComponent(cs.community_id)}`}
                        className="text-blue-600 hover:underline font-mono text-sm"
                      >
                        {cs.community_id}
                      </Link>
                      <span className="text-sm font-mono bg-gray-100 px-2 py-0.5 rounded">
                        {cs.score.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-sm text-gray-600">{cs.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.results.length === 0 &&
            result.community_summaries.length === 0 && (
              <p className="text-gray-500">No results found.</p>
            )}
        </div>
      )}
    </div>
  );
}
