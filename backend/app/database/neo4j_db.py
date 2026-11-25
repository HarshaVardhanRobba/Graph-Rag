from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncManagedTransaction


class Neo4jDatabase:
    """Async Neo4j wrapper.

    ``read`` runs inside a read transaction, so the server rejects any write
    attempted through it. Query-time code must only use ``read``.
    """

    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j") -> None:
        self.database = database
        self.driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(username, password))

    async def verify(self) -> None:
        await self.driver.verify_connectivity()

    async def read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        async def _work(tx: AsyncManagedTransaction) -> list[dict[str, Any]]:
            result = await tx.run(query, params)
            return await result.data()

        async with self.driver.session(database=self.database) as session:
            return await session.execute_read(_work)

    async def write(self, query: str, **params: Any) -> list[dict[str, Any]]:
        async def _work(tx: AsyncManagedTransaction) -> list[dict[str, Any]]:
            result = await tx.run(query, params)
            return await result.data()

        async with self.driver.session(database=self.database) as session:
            return await session.execute_write(_work)

    async def close(self) -> None:
        await self.driver.close()
