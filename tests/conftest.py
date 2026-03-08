import os
import socket

import pytest
from neo4j import AsyncGraphDatabase


def _neo4j_is_available(
    host: str = "localhost",
    port: int = 7687,
    timeout: float = 1.0,
) -> bool:
    """Return True if a TCP connection to the Neo4j bolt port succeeds."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests marked ``requires_neo4j`` when Neo4j is unreachable."""
    if _neo4j_is_available():
        return
    skip_marker = pytest.mark.skip(reason="Neo4j is not available")
    for item in items:
        if "requires_neo4j" in item.keywords:
            item.add_marker(skip_marker)


@pytest.fixture
def neo4j_uri():
    return os.getenv("AGENTIC_MEMORY_NEO4J_URI", "bolt://localhost:7687")


@pytest.fixture
def neo4j_credentials():
    return {
        "user": os.getenv("AGENTIC_MEMORY_NEO4J_USER", "neo4j"),
        "password": os.getenv("AGENTIC_MEMORY_NEO4J_PASSWORD", "password"),
    }


@pytest.fixture
async def neo4j_driver(neo4j_uri, neo4j_credentials):
    driver = AsyncGraphDatabase.driver(
        neo4j_uri,
        auth=(neo4j_credentials["user"], neo4j_credentials["password"]),
    )
    yield driver
    await driver.close()


@pytest.fixture
async def clean_db(neo4j_driver):
    """Wipe all nodes and relationships before each test."""
    async with neo4j_driver.session() as session:
        await session.run("MATCH (n) DETACH DELETE n")
    yield
    async with neo4j_driver.session() as session:
        await session.run("MATCH (n) DETACH DELETE n")
