"""FastAPI entrypoint. Wire deps once at startup, serve /health and /chat."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .agent import Agent, AgentDeps
from .catalog import load_catalog
from .config import get_settings
from .retriever import Retriever
from .schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("shl-agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the catalog + retriever once. Per-request cost stays low."""
    settings = get_settings()
    t0 = time.perf_counter()
    catalog = load_catalog(settings.catalog_path)
    retriever = Retriever(catalog, lexical_only=settings.lexical_only)
    app.state.agent = Agent(AgentDeps(catalog=catalog, retriever=retriever, settings=settings))
    log.info(
        "Startup complete: %d assessments indexed in %.2fs (model=%s)",
        len(catalog),
        time.perf_counter() - t0,
        settings.groq_model,
    )
    yield


app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    version="1.0.0",
    description=(
        "Conversational agent over the SHL Individual Test Solutions catalog. "
        "POST /chat with a messages array; GET /health for readiness."
    ),
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    agent: Agent | None = getattr(request.app.state, "agent", None)
    if agent is None:
        # Should never happen — lifespan failed. Be loud.
        raise HTTPException(status_code=503, detail="Agent not initialized.")
    t0 = time.perf_counter()
    resp = agent.handle(req.messages)
    log.info(
        "chat turn=%d action_recs=%d eoc=%s took=%.0fms",
        len(req.messages),
        len(resp.recommendations),
        resp.end_of_conversation,
        (time.perf_counter() - t0) * 1000,
    )
    return resp


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Convert anything unexpected into a schema-shaped 500 so clients always
    see the same response shape. The evaluator caps each call at 30s and
    expects parseable JSON; a stack-trace HTML response would break scoring.
    """
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    body: dict[str, Any] = {
        "reply": "Sorry, something went wrong on my end. Please try again.",
        "recommendations": [],
        "end_of_conversation": False,
    }
    return JSONResponse(status_code=500, content=body)
