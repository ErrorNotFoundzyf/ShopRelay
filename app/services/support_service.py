"""Transaction boundary for authenticated customer and staff ticket interfaces."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.support_repository import SupportRepository
from app.schemas.support import (
    CloseTicket,
    StaffDecision,
    StartProcessing,
    SupportTicket,
    TicketInformation,
    TicketWithdrawal,
)


class SupportService:
    """Commit state transitions before returning their public response."""

    def __init__(self, factory: async_sessionmaker[AsyncSession]) -> None:
        self.factory = factory

    @asynccontextmanager
    async def _repository(self) -> AsyncIterator[SupportRepository]:
        async with self.factory.begin() as db:
            yield SupportRepository(db)

    async def list(self, user_id: str | None) -> list[SupportTicket]:
        async with self._repository() as repo:
            return await repo.list(user_id)

    async def get(self, ticket_id: str, user_id: str | None) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.get(ticket_id, user_id)

    async def information(
        self, ticket_id: str, user_id: str, command: TicketInformation, trace_id: str
    ) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.supplement(
                ticket_id, user_id, command.expected_version, command.content, trace_id
            )

    async def withdraw(
        self, ticket_id: str, user_id: str, command: TicketWithdrawal, trace_id: str
    ) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.withdraw(ticket_id, user_id, command.expected_version, trace_id)

    async def decide(
        self, ticket_id: str, command: StaffDecision, actor_id: str, trace_id: str
    ) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.decide(ticket_id, command, actor_id, trace_id)

    async def start_processing(
        self, ticket_id: str, command: StartProcessing, actor_id: str, trace_id: str
    ) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.start_processing(ticket_id, command, actor_id, trace_id)

    async def close(
        self, ticket_id: str, command: CloseTicket, actor_id: str, trace_id: str
    ) -> SupportTicket:
        async with self._repository() as repo:
            return await repo.close(ticket_id, command, actor_id, trace_id)
