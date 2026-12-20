-- Execute uma vez no SQL Editor do Supabase (Project > SQL Editor > New query).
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

-- Em produção, ative Row Level Security e use somente a service_role no backend:
-- alter table bb_politicas enable row level security;
