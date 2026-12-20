"""Configuração central: segredos, modelo, embeddings, LangSmith e flags de infraestrutura.

Nenhuma chave fica no código. Os segredos são lidos, nesta ordem, de variável de ambiente, de Colab Secrets e,
somente se `configurar(interativo=True)` for chamado, digitados no prompt (getpass).

Sem OPENAI_API_KEY o pacote continua importável e a camada de dados, as ferramentas determinísticas, os guardrails,
o checkpoint humano e o grafo (com roteamento por palavras-chave) funcionam em "modo sem credenciais".
Sem SUPABASE_*, o vector store cai para memória; sem LANGSMITH_API_KEY, o tracing e a avaliação rodam localmente.
"""
import os
from getpass import getpass
from typing import Optional

MODELO_CHAT = os.environ.get("BB_MODELO_CHAT", "gpt-4o-mini")
MODELO_EMBEDDING = "text-embedding-3-small"
DIM_EMBEDDING = 1536
PROJETO_LANGSMITH = os.environ.get("LANGSMITH_PROJECT", "bookbridge-langgraph")

SEGREDOS = ("OPENAI_API_KEY", "LANGSMITH_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY")

_CACHE = {"llm": None, "emb": None, "chave_llm": None}


def obter_segredo(nome: str, interativo: bool = False) -> Optional[str]:
    valor = os.environ.get(nome)
    if not valor:
        try:
            from google.colab import userdata  # type: ignore
            valor = userdata.get(nome)
        except Exception:
            valor = None
    if not valor and interativo:
        valor = getpass(f"{nome} (Enter para deixar em branco): ") or None
    if valor:
        valor = "".join(str(valor).split())      # chaves e URLs não têm espaços: remove quebras de linha coladas por engano
        os.environ[nome] = valor
    return valor or None


def configurar(interativo: bool = False) -> dict:
    """Carrega os segredos disponíveis, liga o tracing do LangSmith quando houver chave e devolve um resumo."""
    for nome in SEGREDOS:
        obter_segredo(nome, interativo=interativo)
    os.environ["LANGSMITH_PROJECT"] = PROJETO_LANGSMITH
    os.environ["LANGSMITH_TRACING"] = "true" if os.environ.get("LANGSMITH_API_KEY") else "false"
    if os.environ.get("LANGSMITH_API_KEY"):
        try:                                      # valida a chave; se for recusada (403/401), desliga o tracing em vez de poluir a execução
            from langsmith import Client
            next(iter(Client().list_projects(limit=1)), None)
        except Exception as erro:
            os.environ["LANGSMITH_TRACING"] = "false"
            os.environ.pop("LANGSMITH_API_KEY", None)
            print(f"AVISO: LangSmith recusou a chave ({type(erro).__name__}); tracing desativado. Gere uma chave nova e reinicie a sessão.")
    return resumo_ambiente()


def llm_ativo() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def langsmith_ativo() -> bool:
    return bool(os.environ.get("LANGSMITH_API_KEY"))


def supabase_ativo() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY") and llm_ativo()
                and os.environ.get("BB_SUPABASE", "1") != "0")


def obter_llm():
    """Modelo de chat compartilhado (None sem OPENAI_API_KEY)."""
    chave = os.environ.get("OPENAI_API_KEY")
    if not chave:
        return None
    if _CACHE["llm"] is None or _CACHE["chave_llm"] != chave:
        from langchain_openai import ChatOpenAI
        _CACHE["llm"] = ChatOpenAI(model=MODELO_CHAT, temperature=0, max_tokens=1024, timeout=60, max_retries=2)
        _CACHE["chave_llm"] = chave
    return _CACHE["llm"]


def obter_embeddings():
    """Embeddings da OpenAI com a chave; embeddings determinísticos de substituição sem ela."""
    if llm_ativo():
        if _CACHE["emb"] is None or getattr(_CACHE["emb"], "_bb_real", None) is not True:
            from langchain_openai import OpenAIEmbeddings
            emb = OpenAIEmbeddings(model=MODELO_EMBEDDING)
            emb._bb_real = True
            _CACHE["emb"] = emb
        return _CACHE["emb"]
    if _CACHE["emb"] is None or getattr(_CACHE["emb"], "_bb_real", None) is True:
        from langchain_core.embeddings import DeterministicFakeEmbedding
        _CACHE["emb"] = DeterministicFakeEmbedding(size=256)
    return _CACHE["emb"]


def resumo_ambiente() -> dict:
    return {
        "modelo": MODELO_CHAT if llm_ativo() else "indisponível (modo sem credenciais)",
        "embeddings": MODELO_EMBEDDING if llm_ativo() else "determinístico (substituição)",
        "langsmith": f"ativo, projeto {PROJETO_LANGSMITH}" if langsmith_ativo() else "inativo (avaliação local)",
        "vector_store": "supabase_pgvector" if supabase_ativo() else "memória (fallback)",
    }
