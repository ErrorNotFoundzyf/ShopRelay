"""Owned customer tickets and separately authenticated human review endpoints."""

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import current_user, get_container, support_operator
from app.schemas.support import (
    CloseTicket,
    StaffDecision,
    StartProcessing,
    SupportTicket,
    TicketInformation,
    TicketWithdrawal,
)
from app.services.container import AppContainer
from app.services.support_service import SupportService

router = APIRouter(tags=["support"])


def service(container: AppContainer = Depends(get_container)) -> SupportService:
    return SupportService(container.session_factory)


@router.get("/support/tickets", response_model=list[SupportTicket])
async def my_tickets(user_id: str = Depends(current_user), svc: SupportService = Depends(service)):
    return await svc.list(user_id)


@router.get("/support/tickets/{ticket_id}", response_model=SupportTicket)
async def my_ticket(
    ticket_id: str, user_id: str = Depends(current_user), svc: SupportService = Depends(service)
):
    return await svc.get(ticket_id, user_id)


@router.post("/support/tickets/{ticket_id}/information", response_model=SupportTicket)
async def information(
    ticket_id: str,
    command: TicketInformation,
    request: Request,
    user_id: str = Depends(current_user),
    svc: SupportService = Depends(service),
):
    return await svc.information(ticket_id, user_id, command, request.state.trace_id)


@router.post("/support/tickets/{ticket_id}/withdraw", response_model=SupportTicket)
async def withdraw(
    ticket_id: str,
    command: TicketWithdrawal,
    request: Request,
    user_id: str = Depends(current_user),
    svc: SupportService = Depends(service),
):
    return await svc.withdraw(ticket_id, user_id, command, request.state.trace_id)


@router.get("/admin/support/tickets", response_model=list[SupportTicket])
async def review_queue(
    actor: str = Depends(support_operator), svc: SupportService = Depends(service)
):
    return await svc.list(None)


@router.get("/admin/support/tickets/{ticket_id}", response_model=SupportTicket)
async def review_detail(
    ticket_id: str, actor: str = Depends(support_operator), svc: SupportService = Depends(service)
):
    return await svc.get(ticket_id, None)


@router.post("/admin/support/tickets/{ticket_id}/decision", response_model=SupportTicket)
async def decide(
    ticket_id: str,
    command: StaffDecision,
    request: Request,
    actor: str = Depends(support_operator),
    svc: SupportService = Depends(service),
):
    return await svc.decide(ticket_id, command, actor, request.state.trace_id)


@router.post("/admin/support/tickets/{ticket_id}/processing", response_model=SupportTicket)
async def start_processing(
    ticket_id: str,
    command: StartProcessing,
    request: Request,
    actor: str = Depends(support_operator),
    svc: SupportService = Depends(service),
):
    return await svc.start_processing(ticket_id, command, actor, request.state.trace_id)


@router.post("/admin/support/tickets/{ticket_id}/close", response_model=SupportTicket)
async def close_ticket(
    ticket_id: str,
    command: CloseTicket,
    request: Request,
    actor: str = Depends(support_operator),
    svc: SupportService = Depends(service),
):
    return await svc.close(ticket_id, command, actor, request.state.trace_id)
