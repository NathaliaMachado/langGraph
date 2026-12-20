"""Vector store das políticas: Supabase + pgvector em produção, memória como alternativa sem credenciais.

O acesso ao Supabase usa o cliente oficial e a função RPC `match_bb_politicas` (ver `supabase_setup.sql`),
a mesma ideia de `match_documents` apresentada na Aula 6, com tabela própria do projeto.
"""
import os
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from .config import obter_embeddings, supabase_ativo
from .dados import preparar_chunks

TABELA = "bb_politicas"
FUNCAO_RPC = "match_bb_politicas"
K_PADRAO = 3

SUPABASE_SETUP_SQL = """
create extension if not exists vector;

create table if not exists bb_politicas (
  id bigserial primary key,
  content text not null,
  metadata jsonb not null default '{}',
  embedding vector(1536)
);

create or replace function match_bb_politicas (
  query_embedding vector(1536),
  match_count int default 3,
  filter jsonb default '{}'
) returns table (id bigint, content text, metadata jsonb, similarity float)
language plpgsql as $$
#variable_conflict use_column
begin
  return query
  select id, content, metadata, 1 - (bb_politicas.embedding <=> query_embedding) as similarity
  from bb_politicas
  where metadata @> filter
  order by bb_politicas.embedding <=> query_embedding
  limit match_count;
end;
$$;

-- Permissões para o papel usado pelo backend (projetos Supabase novos não concedem acesso automático
-- a tabelas criadas pelo SQL Editor; sem isto a API devolve "permission denied for table bb_politicas").
grant usage on schema public to service_role;
grant all on table bb_politicas to service_role;
grant usage, select on sequence bb_politicas_id_seq to service_role;
grant execute on function match_bb_politicas(vector, int, jsonb) to service_role;
"""


class VectorStorePoliticas:
    """Interface única de busca; `backend` informa onde os vetores realmente estão."""

    def __init__(self) -> None:
        self.chunks: List[Document] = preparar_chunks()
        self.embeddings = obter_embeddings()
        self.backend = "memoria"
        self._memoria = None
        self._cliente = None
        if supabase_ativo():
            try:
                self._iniciar_supabase()
                self.backend = "supabase_pgvector"
            except Exception as erro:  # credencial inválida, SQL de setup não executado, rede...
                self.erro_supabase = f"{type(erro).__name__}: {erro}"
                self._iniciar_memoria()
        else:
            self._iniciar_memoria()

    def _iniciar_memoria(self) -> None:
        self._memoria = InMemoryVectorStore.from_documents(self.chunks, self.embeddings)
        self.backend = "memoria"

    def _iniciar_supabase(self) -> None:
        from supabase import create_client
        self._cliente = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
        existentes = self._cliente.table(TABELA).select("id", count="exact").filter("metadata->>app", "eq", "bookbridge").limit(1).execute()
        if (existentes.count or 0) != len(self.chunks):
            self._cliente.table(TABELA).delete().filter("metadata->>app", "eq", "bookbridge").execute()
            vetores = self.embeddings.embed_documents([c.page_content for c in self.chunks])
            linhas = [{"content": c.page_content, "metadata": {**c.metadata, "app": "bookbridge"}, "embedding": v}
                      for c, v in zip(self.chunks, vetores)]
            self._cliente.table(TABELA).insert(linhas).execute()

    def buscar(self, consulta: str, k: int = K_PADRAO, dominio: str = None) -> List[Tuple[Document, float]]:
        """Devolve (documento, similaridade de cosseno). Maior é mais parecido nos dois backends."""
        if self.backend == "supabase_pgvector":
            filtro: Dict[str, Any] = {"app": "bookbridge"}
            if dominio:
                filtro["dominio"] = dominio
            vetor = self.embeddings.embed_query(consulta)
            resp = self._cliente.rpc(FUNCAO_RPC, {"query_embedding": vetor, "match_count": k, "filter": filtro}).execute()
            return [(Document(page_content=r["content"], metadata=r["metadata"]), float(r["similarity"])) for r in resp.data]
        filtro_fn = (lambda d: d.metadata.get("dominio") == dominio) if dominio else None
        achados = self._memoria.similarity_search_with_score(consulta, k=k, filter=filtro_fn)
        return [(d, float(s)) for d, s in achados]


_STORE = {"obj": None}


def obter_store() -> VectorStorePoliticas:
    if _STORE["obj"] is None:
        _STORE["obj"] = VectorStorePoliticas()
    return _STORE["obj"]


def reiniciar_store() -> None:
    _STORE["obj"] = None


def formatar_trechos(resultados: List[Tuple[Document, float]]) -> str:
    blocos = []
    for doc, similaridade in resultados:
        m = doc.metadata
        blocos.append(f"[Fonte: {m.get('fonte')} | Chunk: {m.get('chunk_id')} | Similaridade: {similaridade:.3f}]\n{doc.page_content}")
    return "\n\n".join(blocos)


def buscar_politicas_vetor(consulta: str) -> str:
    return formatar_trechos(obter_store().buscar(consulta))
