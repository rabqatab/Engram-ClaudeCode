"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { getCommunityDetails, type CommunityDetails } from "@/lib/api";

export default function CommunityDetailPage() {
  const params = useParams();
  const communityId = decodeURIComponent(params.communityId as string);
  const [community, setCommunity] = useState<CommunityDetails | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const data = await getCommunityDetails(communityId);
        setCommunity(data);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load community"
        );
      } finally {
        setLoading(false);
      }
    })();
  }, [communityId]);

  if (loading) return <p className="text-gray-500">Loading...</p>;
  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded p-4 text-red-700">
        {error}
      </div>
    );
  }
  if (!community) return null;

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-900 mb-2">
        Community Details
      </h2>
      <p className="text-sm font-mono text-gray-500 mb-6">{community.id}</p>

      {/* Summary */}
      <div className="bg-white rounded-lg shadow p-4 mb-6">
        <h3 className="font-semibold text-gray-700 mb-2">Summary</h3>
        <p className="text-gray-600">{community.summary || "No summary"}</p>
        <div className="mt-3 flex gap-4 text-sm text-gray-500">
          <span>Members: {community.member_count}</span>
          {community.generated_at && (
            <span>Generated: {community.generated_at}</span>
          )}
        </div>
      </div>

      {/* Members */}
      {community.members.length > 0 && (
        <div className="bg-white rounded-lg shadow p-4">
          <h3 className="font-semibold text-gray-700 mb-3">
            Members ({community.members.length})
          </h3>
          <div className="space-y-2">
            {community.members.map((member) => (
              <div
                key={member.node_id}
                className="flex items-center gap-3 text-sm"
              >
                <Link
                  href={`/nodes/${encodeURIComponent(member.node_id)}`}
                  className="text-blue-600 hover:underline font-mono text-xs"
                >
                  {member.node_id}
                </Link>
                {member.labels.map((label) => (
                  <span
                    key={label}
                    className="bg-gray-100 text-gray-600 px-2 py-0.5 rounded text-xs"
                  >
                    {label}
                  </span>
                ))}
                {member.name && (
                  <span className="text-gray-700">{member.name}</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
