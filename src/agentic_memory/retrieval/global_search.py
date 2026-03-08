"""Global search: embed query -> vector search on Community index -> return summaries.

Global search is the "BROAD" retrieval mode.  It finds relevant community
summaries to answer broad questions like "what is the architecture" or
"give me an overview".  Rather than returning individual nodes, it returns
community-level summaries along with the top member entities from each
community.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService

__all__ = ["CommunityResult", "GlobalSearch"]

logger = logging.getLogger(__name__)

# Vector index name for Community node embeddings.
COMMUNITY_INDEX = "community_embedding"

# Default number of member entities to return per community.
DEFAULT_MEMBERS_PER_COMMUNITY = 10


@dataclass
class CommunityResult:
    """A single community returned by global search.

    Attributes
    ----------
    community_id:
        The unique identifier of the community node (its ``id`` property).
    summary:
        The human-readable summary of the community.
    score:
        The vector similarity score (higher is more relevant).
    key_members:
        A list of dicts describing the top member entities.  Each dict
        contains at minimum ``name`` and ``labels`` keys.
    """

    community_id: str
    summary: str
    score: float
    key_members: list[dict[str, Any]] = field(default_factory=list)


class GlobalSearch:
    """Retrieve community summaries relevant to a broad query.

    Parameters
    ----------
    graph_ops:
        :class:`GraphOperations` instance wired to a live Neo4j connection.
    embedding_service:
        :class:`EmbeddingService` used to embed the query text.
    graph_client:
        :class:`GraphClient` used for raw Cypher queries (e.g. member lookup).
    """

    def __init__(
        self,
        graph_ops: GraphOperations,
        embedding_service: EmbeddingService,
        graph_client: GraphClient,
    ) -> None:
        self._graph = graph_ops
        self._embeddings = embedding_service
        self._client = graph_client

    async def search(
        self,
        query: str,
        top_communities: int | None = None,
        members_per_community: int | None = None,
    ) -> list[CommunityResult]:
        """Run the global search pipeline.

        Steps
        -----
        1. Embed the query text.
        2. Vector-search the ``community_embedding`` index for the top-N
           most relevant communities.
        3. For each community, query its top member nodes via
           ``BELONGS_TO`` edges.
        4. Return :class:`CommunityResult` objects sorted by score
           (highest first).

        Parameters
        ----------
        query:
            Natural-language query string.
        top_communities:
            Maximum number of communities to return.  Falls back to
            ``settings.default_top_k``.
        members_per_community:
            Maximum member entities to fetch per community.  Falls back to
            :data:`DEFAULT_MEMBERS_PER_COMMUNITY`.

        Returns
        -------
        list[CommunityResult]
            Up to *top_communities* results, sorted highest-score-first.
        """
        top_communities = (
            top_communities
            if top_communities is not None
            else settings.default_top_k
        )
        members_per_community = (
            members_per_community
            if members_per_community is not None
            else DEFAULT_MEMBERS_PER_COMMUNITY
        )

        # 1. Embed the query
        query_vector = self._embeddings.embed_query(query)

        # 2. Vector search on the community embedding index
        community_records = await self._graph.vector_search(
            COMMUNITY_INDEX, query_vector, top_k=top_communities,
        )
        logger.debug(
            "Community vector search returned %d results", len(community_records),
        )

        if not community_records:
            return []

        # 3. Fetch top members for each community concurrently
        member_tasks = [
            self._get_top_members(
                record["props"].get("id", ""),
                limit=members_per_community,
            )
            for record in community_records
        ]
        member_results = await asyncio.gather(*member_tasks, return_exceptions=True)

        # 4. Build CommunityResult objects
        results: list[CommunityResult] = []
        for record, members in zip(community_records, member_results):
            props = record.get("props", {})
            community_id = props.get("id", "")
            summary = props.get("summary", "")
            score = float(record.get("score", 0.0))

            if isinstance(members, BaseException):
                logger.warning(
                    "Failed to fetch members for community %s: %s",
                    community_id,
                    members,
                )
                key_members: list[dict[str, Any]] = []
            else:
                key_members = members

            results.append(CommunityResult(
                community_id=community_id,
                summary=summary,
                score=score,
                key_members=key_members,
            ))

        # Already sorted by score DESC from vector_search, but sort explicitly
        # to guarantee ordering.
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    async def _get_top_members(
        self,
        community_id: str,
        limit: int = DEFAULT_MEMBERS_PER_COMMUNITY,
    ) -> list[dict[str, Any]]:
        """Query the top member nodes of a community via BELONGS_TO edges.

        Members are nodes that have a ``BELONGS_TO`` relationship pointing
        to the Community node.  We return them ordered by the edge
        confidence (descending), limited to *limit* results.

        Parameters
        ----------
        community_id:
            The ``id`` property of the Community node.
        limit:
            Maximum number of members to return.

        Returns
        -------
        list[dict[str, Any]]
            Each dict contains ``name``, ``labels``, and ``properties``
            of the member node.
        """
        query = """
            MATCH (member)-[r:BELONGS_TO]->(c:Community {id: $community_id})
            RETURN elementId(member) AS id,
                   labels(member) AS labels,
                   properties(member) AS properties
            ORDER BY coalesce(r.confidence, 1.0) DESC
            LIMIT $limit
        """
        records = await self._client.execute(query, {
            "community_id": community_id,
            "limit": limit,
        })
        return [
            {
                "id": rec.get("id", ""),
                "name": rec.get("properties", {}).get("name", ""),
                "labels": rec.get("labels", []),
                "properties": rec.get("properties", {}),
            }
            for rec in records
        ]
