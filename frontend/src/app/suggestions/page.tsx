"use client";

import { useEffect, useState } from "react";
import { getSuggestions, postFeedback, type Suggestion } from "@/lib/api";

export default function SuggestionsPage() {
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState<string | null>(null);

  const fetchSuggestions = async () => {
    try {
      setLoading(true);
      const data = await getSuggestions();
      setSuggestions(data.suggestions);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to fetch suggestions"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchSuggestions();
  }, []);

  const handleFeedback = async (
    suggestion: Suggestion,
    action: "edge_accepted" | "edge_rejected",
    reason?: string
  ) => {
    const key = `${suggestion.source_id}-${suggestion.target_id}`;
    try {
      setSubmitting(key);
      await postFeedback({
        action,
        source_id: suggestion.source_id,
        target_id: suggestion.target_id,
        reason,
      });
      // Remove the card on successful feedback
      setSuggestions((prev) =>
        prev.filter(
          (s) =>
            s.source_id !== suggestion.source_id ||
            s.target_id !== suggestion.target_id
        )
      );
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to submit feedback"
      );
    } finally {
      setSubmitting(null);
    }
  };

  if (loading) {
    return <p className="text-gray-500">Loading suggestions...</p>;
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-2xl font-bold text-gray-900">
          Edge Suggestions
        </h2>
        <button
          onClick={fetchSuggestions}
          className="px-3 py-1 bg-gray-200 hover:bg-gray-300 rounded text-sm"
        >
          Refresh
        </button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded p-4 text-red-700 mb-4">
          {error}
        </div>
      )}

      {suggestions.length === 0 ? (
        <p className="text-gray-500">No pending suggestions.</p>
      ) : (
        <div className="space-y-4">
          {suggestions.map((s) => {
            const key = `${s.source_id}-${s.target_id}`;
            const isSubmitting = submitting === key;

            return (
              <div key={key} className="bg-white rounded-lg shadow p-4">
                <div className="flex justify-between items-start mb-3">
                  <div>
                    <span className="text-xs bg-blue-100 text-blue-700 px-2 py-0.5 rounded">
                      {s.edge_type}
                    </span>
                    <span className="ml-2 text-xs text-gray-500">
                      confidence: {s.confidence.toFixed(2)}
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 text-sm mb-3">
                  <div>
                    <p className="text-gray-500 text-xs">Source</p>
                    <p className="font-mono text-xs truncate">{s.source_id}</p>
                    <p className="text-gray-600">{s.source_label}</p>
                  </div>
                  <div className="flex items-center justify-center text-gray-400">
                    &rarr;
                  </div>
                  <div>
                    <p className="text-gray-500 text-xs">Target</p>
                    <p className="font-mono text-xs truncate">{s.target_id}</p>
                    <p className="text-gray-600">{s.target_label}</p>
                  </div>
                </div>

                {s.reason && (
                  <p className="text-sm text-gray-600 mb-3">
                    Reason: {s.reason}
                  </p>
                )}

                <div className="flex gap-2">
                  <button
                    onClick={() => handleFeedback(s, "edge_accepted")}
                    disabled={isSubmitting}
                    className="px-3 py-1 bg-green-600 text-white rounded text-sm hover:bg-green-700 disabled:opacity-50"
                  >
                    Accept
                  </button>
                  <button
                    onClick={() => handleFeedback(s, "edge_rejected")}
                    disabled={isSubmitting}
                    className="px-3 py-1 bg-red-600 text-white rounded text-sm hover:bg-red-700 disabled:opacity-50"
                  >
                    Reject
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
