"""Ponto de entrada para LangGraph Platform / `langgraph dev` (assistants, threads e runs).

A plataforma injeta o próprio checkpointer (Postgres em produção), por isso o grafo é compilado sem ele.
Referenciado em langgraph.json: "bookbridge": "./bookbridge/plataforma.py:grafo".
"""
from .config import configurar
from .grafo import construir_grafo

configurar()
grafo = construir_grafo(checkpointer=None)
