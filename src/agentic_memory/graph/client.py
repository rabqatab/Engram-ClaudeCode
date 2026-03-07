from typing import Any

from neo4j import AsyncGraphDatabase, AsyncDriver


class GraphClient:
    """Async Neo4j driver wrapper."""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self._uri = uri
        self._auth = (user, password)
        self._database = database
        self._driver: AsyncDriver | None = None

    async def connect(self) -> None:
        self._driver = AsyncGraphDatabase.driver(self._uri, auth=self._auth)

    async def close(self) -> None:
        if self._driver:
            await self._driver.close()
            self._driver = None

    async def verify_connectivity(self) -> bool:
        assert self._driver is not None, "Call connect() first"
        await self._driver.verify_connectivity()
        return True

    async def execute(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        assert self._driver is not None, "Call connect() first"
        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, params or {})
            records = await result.data()
            return records

    async def execute_write(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        assert self._driver is not None, "Call connect() first"
        async with self._driver.session(database=self._database) as session:

            async def _tx(tx):
                result = await tx.run(query, params or {})
                return await result.data()

            return await session.execute_write(_tx)
