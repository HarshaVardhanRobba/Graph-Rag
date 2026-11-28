from collections.abc import AsyncGenerator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database.postgres import PostgresDatabase


async def get_postgres_session(
    request: Request,
) -> AsyncGenerator[AsyncSession, None]:
    database: PostgresDatabase = request.app.state.postgres

    async with database.session_factory() as session:
        yield session
