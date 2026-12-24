# BookBridge Multiagente com LangGraph

Projeto de disciplina **Arquiteturas Multiagentes com LangGraph** (continuação do projeto *Agentes Cognitivos com LangChain*).
O BookBridge, livraria de livros técnicos importados, deixa de ser um agente único com 11 ferramentas e passa a ser um sistema multiagente:
um **supervisor** roteia entre especialistas de **catálogo**, **políticas** e **logística**; um **auditor** verifica cada resposta; e o registro de pedidos
só acontece após **autorização humana** (`interrupt`).

```
START -> entrada (guardrails, kill switch) -> supervisor <-> catalogo | politicas | logistica   (subgrafos ReAct, com watchdog)
                                                        <-> pedido  (interrupt: autorização humana)
      -> compor -> auditar (consenso ponderado + fidelidade; reflexão 1x) -> finalizar (guardrail de saída) -> END
```

## Estrutura

```
bookbridge/
  config.py        segredos (env, Colab Secrets, getpass), modelo, embeddings, flags (LLM, LangSmith, Supabase)
  dados.py         catálogo, pedidos e políticas (SQLite)
  ferramentas.py   ferramentas do Projeto 1 + propor_pedido / efetivar_pedido
  vetor.py         Supabase + pgvector (RPC match_bb_politicas) com fallback em memória
  estado.py        estado do grafo (quadro-negro) e reducers com reinício por turno
  agentes.py       subgrafos ReAct dos especialistas, adaptadores, watchdog, modo sem LLM
  grafo.py         supervisor, pedido (HITL), compositor, auditor, finalização, streaming, checkpointer
  auditor.py       3 camadas de verificação + fidelidade às instruções + consenso ponderado
  guardrails.py    entrada/saída, kill switch, controle de double-texting
  watchdog.py      timeout + nova tentativa adaptativa (+ injeção de falhas para demonstração)
  alternativas.py  monólito ReAct, Plan-and-Execute, hierárquico com AgentTool, adaptador do grafo principal
  avaliacao.py     15 casos, 7 avaliadores (resposta, passo, trajetória), execução local e LangSmith
  a2a_sim.py       Agent Cards e negociação Contract-Net assíncrona (simulação)
  crew_poc.py      comparação LangGraph x CrewAI no especialista de políticas (CrewAI em venv separado)
  crew_worker.py   processo do CrewAI executado nesse venv
  api.py           LangServe (FastAPI)          plataforma.py   entrada do LangGraph Platform
  supabase_setup.sql
app_streamlit.py   interface para a demonstração
Arquiteturas_Multiagentes_LangGraph_BookBridge.ipynb   notebook narrativo (5 partes)
tests/             testes sem credenciais (pytest)
scripts/           exemplo de cliente da LangGraph Platform
langgraph.json  requirements.txt  pyproject.toml  .env.example
```

## Como rodar

### Colab
1. Envie a pasta do projeto (ou preencha `REPO_URL` no notebook) e abra `Arquiteturas_Multiagentes_LangGraph_BookBridge.ipynb`.
2. Em **Secrets** do Colab, cadastre `OPENAI_API_KEY` e, se quiser, `LANGSMITH_API_KEY`, `SUPABASE_URL` e `SUPABASE_SERVICE_ROLE_KEY`.
3. Execute as células em ordem (cerca de 30 a 45 minutos; a seção 4.5 é a mais longa).

### Local
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # preencha as chaves (o .env não é versionado)
set -a; source .env; set +a
python -m bookbridge              # chat no terminal, com autorização humana de pedidos
streamlit run app_streamlit.py    # interface web
uvicorn bookbridge.api:app --port 8000      # API LangServe  (docs em /docs e /bookbridge/playground)
pip install -U "langgraph-cli[inmem]" && langgraph dev     # LangGraph Platform local (Studio)
python scripts/exemplo_plataforma.py        # assistants, threads e runs pelo SDK
pytest -q                          # testes sem credenciais
```

### Sem credenciais (para quem avalia)
Sem `OPENAI_API_KEY`, tudo continua funcionando em **modo sem credenciais**: roteamento por palavras-chave, especialistas que chamam ferramentas determinísticas,
embeddings determinísticos, vector store em memória, guardrails, checkpoint humano e auditor de fidelidade. Só as células que exigem raciocínio do LLM pedem a chave.
Sem Supabase o vector store usa memória; sem LangSmith a avaliação roda localmente (DataFrame e CSV).

### Supabase (uma vez)
Cole `bookbridge/supabase_setup.sql` no **SQL Editor** do projeto Supabase. A `service_role` é secreta: use só no backend e nunca a publique.

## Onde cada requisito está

| Requisito | Onde |
|---|---|
| Agente em `StateGraph`, checkpointer, threads | `grafo.py` (`construir_grafo`, `criar_checkpointer`), notebook 1.3 |
| Trim, filter, merge de histórico | `grafo.py` (`historico_para_modelo`, `podar_estado`), notebook 1.4 |
| Classificação LLM Call / Chain / Router; ReAct com `ToolNode`/`tools_condition` | `agentes.py` (`construir_subgrafo`), notebook 1.2 |
| Alternativa ao ReAct (Plan-and-Execute) e comparação | `alternativas.py`, notebook 1.5 |
| Supervisor, subgrafos, especialistas | `grafo.py`, `agentes.py`, notebook 2 |
| Memória compartilhada e privada, resolução de conflitos | `estado.py`, notebook 2.3 |
| Verificação cruzada e coordenação medida ponta a ponta | `auditor.py`, `avaliacao.py`, notebook 4.5 |
| Saída estruturada e streaming | `grafo.py` (`Roteamento`, `transmitir`), notebook 2.4 |
| HITL (`interrupt`/retomar) | `grafo.py` (`no_pedido`), notebook 3.1 |
| Double-texting | `guardrails.py` (`ControladorThreads`), notebook 3.3 |
| Guardrails, kill switch, análise de riscos | `guardrails.py`, notebook 3.2 e 3.6 |
| A2A (cards, negociação assíncrona) e ACP | `a2a_sim.py`, notebook 3.5 |
| Supabase + pgvector | `vetor.py`, `supabase_setup.sql`, notebook 4.1 |
| LangServe, LangGraph Platform | `api.py`, `plataforma.py`, `langgraph.json`, notebook 4.2 e 4.3 |
| LangSmith: tracing, dataset, avaliadores, 3 granularidades | `avaliacao.py`, notebook 4.4 a 4.6 |
| Consenso ponderado, fidelidade às instruções, watchdog | `auditor.py`, `watchdog.py`, notebook 3.4 e 5.1 |
| Redesenho hierárquico com `AgentTool`, pattern-first, CrewAI | `alternativas.py`, `crew_poc.py`, notebook 5 |

## Limitações
- A negociação A2A é uma **simulação em processo único**; o formato do Agent Card e o fluxo Contract-Net são reais, o transporte HTTP não.
- Guardrails determinísticos (regex) cobrem padrões conhecidos; injeções novas ou indiretas não são garantidas.
- O juiz LLM e a camada NLI usam o mesmo modelo que gera as respostas.
- Dados de catálogo e políticas são de demonstração. A cotação usa APIs públicas, com valor de contingência sinalizado quando todas falham.

## Uso de IA
Este trabalho foi desenvolvido com apoio extensivo do assistente Claude (Anthropic) para estruturar a arquitetura e escrever versões iniciais do código, do notebook e do relatório.
A execução, a conferência dos resultados, a análise dos traces e as decisões finais são da autora.

## Video de apresentação
https://youtu.be/HbPHfUSEhb4
