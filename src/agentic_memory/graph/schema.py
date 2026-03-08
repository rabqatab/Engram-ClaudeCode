"""Neo4j schema setup: uniqueness constraints and vector indexes."""

from agentic_memory.graph.client import GraphClient
from agentic_memory.config import settings


async def setup_schema(client: GraphClient) -> None:
    """Create constraints, indexes, and vector indexes for the knowledge graph."""

    constraints = [
        ("code_symbol_unique",
         "CREATE CONSTRAINT code_symbol_unique IF NOT EXISTS "
         "FOR (n:CodeSymbol) REQUIRE (n.file_path, n.name) IS UNIQUE"),
        ("doc_chunk_unique",
         "CREATE CONSTRAINT doc_chunk_unique IF NOT EXISTS "
         "FOR (n:DocChunk) REQUIRE (n.file_path, n.anchor) IS UNIQUE"),
        ("entity_unique",
         "CREATE CONSTRAINT entity_unique IF NOT EXISTS "
         "FOR (n:Entity) REQUIRE n.name IS UNIQUE"),
        ("memory_unique",
         "CREATE CONSTRAINT memory_unique IF NOT EXISTS "
         "FOR (n:Memory) REQUIRE n.key IS UNIQUE"),
        ("community_unique",
         "CREATE CONSTRAINT community_unique IF NOT EXISTS "
         "FOR (n:Community) REQUIRE n.id IS UNIQUE"),
        ("conversation_unique",
         "CREATE CONSTRAINT conversation_unique IF NOT EXISTS "
         "FOR (n:Conversation) REQUIRE n.session_id IS UNIQUE"),
        ("turn_unique",
         "CREATE CONSTRAINT turn_unique IF NOT EXISTS "
         "FOR (n:ConversationTurn) REQUIRE n.turn_id IS UNIQUE"),
    ]

    for _name, query in constraints:
        await client.execute(query)

    dim = settings.embedding_dimensions
    vector_indexes = [
        f"""CREATE VECTOR INDEX doc_chunk_embedding IF NOT EXISTS
            FOR (n:DocChunk) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX entity_embedding IF NOT EXISTS
            FOR (n:Entity) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX memory_embedding IF NOT EXISTS
            FOR (n:Memory) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX community_embedding IF NOT EXISTS
            FOR (n:Community) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX code_symbol_embedding IF NOT EXISTS
            FOR (n:CodeSymbol) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX conversation_turn_embedding IF NOT EXISTS
            FOR (n:ConversationTurn) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX conversation_embedding IF NOT EXISTS
            FOR (n:Conversation) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
    ]

    for query in vector_indexes:
        await client.execute(query)
