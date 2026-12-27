"""Dependencies shared by the API routes."""

from typing import Annotated

from fastapi import Depends, Request

from relay.core.chat_service import ChatService


def get_chat_service(request: Request) -> ChatService:
    service: ChatService = request.app.state.chat_service
    return service


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
