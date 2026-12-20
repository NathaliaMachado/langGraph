"""API HTTP do BookBridge com LangServe (FastAPI): `uvicorn bookbridge.api:app --port 8000`.

Rotas geradas pelo LangServe em /bookbridge: /invoke, /batch, /stream, /playground e /input_schema.
O estado vive no checkpointer, identificado por `thread_id`. Autorização humana: a resposta traz `pendente_autorizacao`;
o cliente reenvia a mesma `thread_id` com `decisao` = "aprovar" ou "rejeitar". O controle de double-texting é `enqueue` por thread.
"""
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda

from .grafo import construir_grafo, invocar, retomar
from .guardrails import ControladorThreads


class Entrada(BaseModel):
    pergunta: Optional[str] = Field(default=None, description="Mensagem do cliente (omitir ao enviar apenas a decisão).")
    thread_id: str = Field(default="api-sessao-1", description="Identificador da conversa (persistente no checkpointer).")
    cliente_id: str = Field(default="cliente", description="Nome do cliente.")
    decisao: Optional[str] = Field(default=None, description="'aprovar' ou 'rejeitar' para retomar uma autorização pendente.")


class Saida(BaseModel):
    resposta: str
    pendente_autorizacao: Optional[dict] = None
    especialistas: List[str] = []
    ferramentas: List[str] = []
    escalar_humano: bool = False
    guardrails: List[str] = []


_GRAFO = {"obj": None}


def grafo():
    if _GRAFO["obj"] is None:
        _GRAFO["obj"] = construir_grafo()
    return _GRAFO["obj"]


def _turno(thread_id: str, texto: str, cliente_id: str):
    return invocar(grafo(), texto, thread_id, cliente_id)


_CONTROLADOR = ControladorThreads(_turno)


def atender(entrada) -> Saida:
    req = entrada if isinstance(entrada, Entrada) else Entrada.model_validate(entrada)
    if req.decisao:
        r = retomar(grafo(), req.thread_id, req.decisao)
    else:
        r = _CONTROLADOR.enviar(req.thread_id, req.pergunta or "", req.cliente_id, estrategia="enqueue").get("resultado")
    return Saida(resposta=r["resposta"], pendente_autorizacao=r["pendente_autorizacao"], especialistas=r["especialistas"],
                 ferramentas=r["ferramentas"], escalar_humano=r["escalar_humano"], guardrails=r["guardrails"])


app = FastAPI(title="BookBridge Multiagente", version="1.0.0",
              description="Supervisor + especialistas (LangGraph) servido via LangServe.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


try:
    from langserve import add_routes
    add_routes(app, RunnableLambda(atender).with_types(input_type=Entrada, output_type=Saida), path="/bookbridge")
except ImportError:       # sem LangServe, mantém uma rota POST equivalente
    @app.post("/bookbridge/invoke")
    def invoke(entrada: Entrada) -> Saida:
        return atender(entrada)
