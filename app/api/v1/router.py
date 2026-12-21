"""Version 1 API router aggregating all feature routers."""

from fastapi import APIRouter

from app.api.v1.endpoints import admin, auth, chat, conversations, documents

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(chat.router)
api_router.include_router(documents.router)
api_router.include_router(conversations.router)
api_router.include_router(admin.router)
