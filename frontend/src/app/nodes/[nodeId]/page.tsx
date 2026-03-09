"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { getNodeDetails, type NodeDetails } from "@/lib/api";

export default function NodeDetailPage() {
  const params = useParams();
  const nodeId = decodeURIComponent(params.nodeId as string);
  const [node, setNode] = useState<NodeDetails | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const data = await getNodeDetails(nodeId);
        setNode(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load node");
      } finally {
        setLoading(false);
      }
    })();
  }, [nodeId]);

  if (loading) return <p className="text-gray-500">Loading...</p>;
  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded p-4 text-red-700">
        {error}
      </div>
    );
  }
  if (!node) return null;

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-900 mb-2">Node Details</h2>
      <p className="text-sm font-mono text-gray-500 mb-6">{node.node_id}</p>

      {/* Labels */}
      <div className="mb-4">
        {node.labels.map((label) => (
          <span
            key={label}
            className="inline-block bg-blue-100 text-blue-700 px-2 py-0.5 rounded text-sm mr-2"
          >
            {label}
          </span>
        ))}
      </div>

      {/* Properties */}
      <div className="bg-white rounded-lg shadow p-4 mb-6">
        <h3 className="font-semibold text-gray-700 mb-3">Properties</h3>
        <table className="w-full text-sm">
          <tbody>
            {Object.entries(node.properties).map(([key, value]) => (
              <tr key={key} className="border-b border-gray-100">
                <td className="py-1.5 font-medium text-gray-600 w-1/4">
                  {key}
                </td>
                <td className="py-1.5 text-gray-800 break-all">
                  {String(value).substring(0, 500)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Outgoing relationships */}
      {node.outgoing_relationships.length > 0 && (
        <div className="bg-white rounded-lg shadow p-4 mb-6">
          <h3 className="font-semibold text-gray-700 mb-3">
            Outgoing Relationships ({node.outgoing_relationships.length})
          </h3>
          <div className="space-y-2">
            {node.outgoing_relationships.map((rel, i) => (
              <div key={i} className="flex items-center gap-2 text-sm">
                <span className="bg-green-100 text-green-700 px-2 py-0.5 rounded text-xs">
                  {rel.rel_type}
                </span>
                <span className="text-gray-400">&rarr;</span>
                <Link
                  href={`/nodes/${encodeURIComponent(rel.target_id!)}`}
                  className="text-blue-600 hover:underline font-mono text-xs"
                >
                  {rel.target_id}
                </Link>
                {rel.target_labels && (
                  <span className="text-gray-400 text-xs">
                    [{rel.target_labels.join(", ")}]
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Incoming relationships */}
      {node.incoming_relationships.length > 0 && (
        <div className="bg-white rounded-lg shadow p-4">
          <h3 className="font-semibold text-gray-700 mb-3">
            Incoming Relationships ({node.incoming_relationships.length})
          </h3>
          <div className="space-y-2">
            {node.incoming_relationships.map((rel, i) => (
              <div key={i} className="flex items-center gap-2 text-sm">
                <Link
                  href={`/nodes/${encodeURIComponent(rel.source_id!)}`}
                  className="text-blue-600 hover:underline font-mono text-xs"
                >
                  {rel.source_id}
                </Link>
                {rel.source_labels && (
                  <span className="text-gray-400 text-xs">
                    [{rel.source_labels.join(", ")}]
                  </span>
                )}
                <span className="text-gray-400">&rarr;</span>
                <span className="bg-purple-100 text-purple-700 px-2 py-0.5 rounded text-xs">
                  {rel.rel_type}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
