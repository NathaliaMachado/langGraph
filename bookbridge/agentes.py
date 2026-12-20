"""Agentes especialistas: cada um é um subgrafo ReAct (modelo -> ToolNode -> modelo) com ferramentas e prompt próprios.

Arquitetura cognitiva: ReAct explícito em `StateGraph`, com `ToolNode` e `tools_condition` (Aula 2). O modelo decide a próxima
ferramenta a cada passo; o laço termina quando o modelo responde sem chamar ferramentas.

Memória privada: o `messages` do subgrafo é local. O nó-adaptador (`criar_no_especialista`) traduz o estado do pai
para o do filho e devolve apenas o resumo e as evidências (Aula 3, "função wrapper").
"""
import json
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import obter_llm
from .estado import dicionario
from .ferramentas import (FERRAMENTAS_CATALOGO, FERRAMENTAS_LOGISTICA, FERRAMENTAS_POLITICAS, consultar_cep, calcular_frete,
                          estimar_prazo_entrega, extrair_proposta, buscar_politicas, cotacao_usd_brl)
from .watchdog import INSTRUCAO_NIVEL, FalhaEspecialista, aplicar_injecao, com_watchdog

LIMITE_RECURSAO = 14

BASE_COMUM = (
    "Você é um especialista interno da BookBridge, livraria de livros técnicos importados. Seu resultado será usado por outro agente "
    "para redigir a resposta ao cliente; entregue fatos, valores com unidade (R$ ou US$) e as fontes, em no máximo 6 linhas, sem saudação. "
    "Nunca invente: se a ferramenta não trouxer o dado, diga que não foi encontrado. Se faltar um dado indispensável "
    "(título ambíguo, quantidade, CEP ou UF), diga exatamente qual dado falta, em vez de supor. Preços do catálogo estão em USD. "
    "O cliente desta sessão é '{cliente_id}'."
)

PROMPT_CATALOGO = BASE_COMUM + (
    "\nSUA ÁREA: catálogo, preços, estoque, pedidos já existentes, recomendação de leitura e preferências do cliente.\n"
    "- Dados de livros e pedidos só valem se vierem de consultar_dados_sql.\n"
    "- Para converter USD em BRL, use cotacao_usd_brl e depois calcular_preco_em_brl com a cotação retornada, nunca de cabeça.\n"
    "- Se o cliente diz 'o do Chip' e há mais de um livro dela, pergunte qual em vez de escolher.\n"
    "- Registre preferências duradouras com gravar_preferencia e consulte com consultar_preferencias quando ele falar do passado."
)

PROMPT_POLITICAS = BASE_COMUM + (
    "\nSUA ÁREA: regras da loja (frete, prazos, trocas, devoluções, estornos, pagamento, câmbio, fidelidade, atendimento).\n"
    "- Toda regra deve vir de buscar_politicas; cite a fonte entre colchetes, como [BB-FRETE-2026-V2].\n"
    "- Arrependimento (7 dias corridos) e defeito ou avaria (30 dias) são regras diferentes: use a que o cliente perguntou.\n"
    "- Reproduza prazos e valores exatamente como constam, sem combinar prazos diferentes em uma frase.\n"
    "- Se nada relevante vier da busca, diga que não há informação, sem inventar."
)

PROMPT_LOGISTICA = BASE_COMUM + (
    "\nSUA ÁREA: CEP, UF, frete, prazo de entrega e PREPARAÇÃO de pedidos.\n"
    "- Descubra a UF com consultar_cep quando só houver CEP. Calcule o frete com calcular_frete (precisa de UF e subtotal em R$).\n"
    "- O subtotal em R$ pode estar nos 'Dados já levantados' abaixo; se não estiver, diga que falta o subtotal.\n"
    "- Para prazo use estimar_prazo_entrega (informe se há estoque nacional).\n"
    "- Para comprar, chame propor_pedido com o título exato. Você NÃO registra o pedido: ele só é efetivado após a autorização humana.\n"
    "- Quando propor um pedido, resuma título, quantidade, subtotal em R$ e frete."
)

ESPECIALISTAS = {
    "catalogo": (PROMPT_CATALOGO, FERRAMENTAS_CATALOGO),
    "politicas": (PROMPT_POLITICAS, FERRAMENTAS_POLITICAS),
    "logistica": (PROMPT_LOGISTICA, FERRAMENTAS_LOGISTICA),
}


def construir_subgrafo(ferramentas: list):
    """Subgrafo ReAct genérico. O prompt de sistema vem na primeira mensagem de `messages`."""
    llm = obter_llm()
    if llm is None:
        raise RuntimeError("Subgrafo ReAct exige OPENAI_API_KEY; sem credenciais use o modo de ferramentas diretas.")
    modelo = llm.bind_tools(ferramentas)

    def chamar_modelo(state: MessagesState):
        return {"messages": [modelo.invoke(state["messages"])]}

    b = StateGraph(MessagesState)
    b.add_node("modelo", chamar_modelo)
    b.add_node("tools", ToolNode(ferramentas, handle_tool_errors=True))
    b.add_edge(START, "modelo")
    b.add_conditional_edges("modelo", tools_condition)
    b.add_edge("tools", "modelo")
    try:
        return b.compile(checkpointer=False)   # memória privada e efêmera: não herda o checkpointer do pai
    except TypeError:                          # versões antigas do LangGraph
        return b.compile()


_SUBGRAFOS: Dict[str, Any] = {}


def obter_subgrafo(nome: str):
    if nome not in _SUBGRAFOS:
        _SUBGRAFOS[nome] = construir_subgrafo(ESPECIALISTAS[nome][1])
    return _SUBGRAFOS[nome]


def evidencias_das_mensagens(mensagens: List[Any]) -> List[str]:
    """Converte os ToolMessage do subgrafo em linhas de evidência '[ferramenta(args)] saída'."""
    chamadas: Dict[str, Any] = {}
    for m in mensagens:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                chamadas[tc["id"]] = tc
    evidencias = []
    for m in mensagens:
        if isinstance(m, ToolMessage):
            tc = chamadas.get(m.tool_call_id, {"name": m.name or "ferramenta", "args": {}})
            evidencias.append(f"[{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})]\n{m.content}")
    return evidencias


def nomes_das_ferramentas(mensagens: List[Any]) -> List[str]:
    return [tc["name"] for m in mensagens if isinstance(m, AIMessage) for tc in m.tool_calls]


def _ultima_pergunta(state: dict) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _contexto_compartilhado(state: dict, nome: str) -> str:
    """Memória compartilhada: o que os OUTROS especialistas já levantaram neste turno."""
    outros = {k: v for k, v in dicionario(state, "resultados").items() if k != nome and k != "pedido"}
    if not outros:
        return "(nada levantado ainda)"
    return "\n".join(f"- ({k}) {v}" for k, v in outros.items())


def _historico_curto(state: dict, limite: int = 6) -> str:
    linhas = []
    for m in state.get("messages", [])[-(limite + 1):-1]:
        papel = "Cliente" if isinstance(m, HumanMessage) else "Bia"
        linhas.append(f"{papel}: {m.content}")
    return "\n".join(linhas) or "(início da conversa)"


def criar_no_especialista(nome: str):
    """Nó-adaptador do especialista no grafo pai: traduz estado, executa sob watchdog e devolve só o resumo."""

    def no(state: dict, config: RunnableConfig) -> dict:
        prompt, _ = ESPECIALISTAS[nome]
        pergunta = _ultima_pergunta(state)
        cliente = state.get("cliente_id", "cliente")

        if obter_llm() is None:      # modo sem credenciais: ferramentas determinísticas
            r = executar_sem_llm(nome, pergunta)
            return {"resultados": {nome: r["resumo"]}, "evidencias": r["evidencias"], "concluidos": [nome],
                    "ferramentas_usadas": r["ferramentas"]}

        def executar(nivel: str) -> Dict[str, Any]:
            aplicar_injecao(nome)      # permite demonstrar timeout/erro controlado
            extra = INSTRUCAO_NIVEL[nivel]
            sistema = prompt.format(cliente_id=cliente) + ("\n" + extra if extra else "")
            humano = (f"Histórico recente:\n{_historico_curto(state)}\n\nDados já levantados por outros especialistas neste atendimento:\n"
                      f"{_contexto_compartilhado(state, nome)}\n\nPedido atual do cliente: {pergunta}")
            return obter_subgrafo(nome).invoke({"messages": [SystemMessage(content=sistema), HumanMessage(content=humano)]},
                                               config={"callbacks": config.get("callbacks"), "recursion_limit": LIMITE_RECURSAO})

        try:
            saida, tentativas = com_watchdog(executar, nome)
        except FalhaEspecialista as erro:
            return {"resultados": {nome: f"ESPECIALISTA_INDISPONIVEL: {nome} não respondeu a tempo; não há dados confiáveis desta área."},
                    "concluidos": [nome], "falhas": [{"especialista": nome, "erro": str(erro)[:300]}],
                    "decisoes": [f"watchdog: {nome} falhou em todas as tentativas"]}
        mensagens = saida["messages"]
        resumo = mensagens[-1].content if mensagens else ""
        evidencias = evidencias_das_mensagens(mensagens)
        atualizacao: Dict[str, Any] = {
            "resultados": {nome: resumo if isinstance(resumo, str) else str(resumo)},
            "evidencias": evidencias, "concluidos": [nome], "ferramentas_usadas": nomes_das_ferramentas(mensagens),
        }
        if len(tentativas) > 1:
            atualizacao["decisoes"] = [f"watchdog: {nome} recuperado na tentativa {len(tentativas)} ({tentativas[-1]['nivel']})"]
        if nome == "logistica":
            for ev in evidencias:
                proposta = extrair_proposta(ev)
                if proposta:
                    atualizacao["proposta_pedido"] = proposta
        return atualizacao

    no.__name__ = f"no_{nome}"
    return no


# ---------------------------------------------------------------------------------------------
# Modo sem credenciais: o "especialista" chama ferramentas determinísticas a partir de palavras-chave.
# Serve para o avaliador executar o grafo inteiro sem chaves (roteamento, guardrails, checkpoint, HITL).
# ---------------------------------------------------------------------------------------------
def executar_sem_llm(nome: str, pergunta: str) -> Dict[str, Any]:
    import re
    p = pergunta.lower()
    saidas: List[str] = []
    usadas: List[str] = []

    def chamar(ferramenta, **kwargs):
        saida = ferramenta.invoke(kwargs)
        saidas.append(f"[{ferramenta.name}({json.dumps(kwargs, ensure_ascii=False)})]\n{saida}")
        usadas.append(ferramenta.name)
        return saida

    if nome == "politicas":
        chamar(buscar_politicas, consulta=pergunta)
    elif nome == "catalogo":
        if "cota" in p or "dólar" in p or "dolar" in p:
            chamar(cotacao_usd_brl, consulta="USD/BRL")
        else:
            from .ferramentas import executar_sql_somente_leitura
            linhas = executar_sql_somente_leitura("SELECT titulo, preco_usd, estoque FROM livros", limite=20)
            saidas.append("[catalogo_direto]\n" + json.dumps(linhas, ensure_ascii=False))
            usadas.append("consultar_dados_sql")
    elif nome == "logistica":
        cep = re.search(r"\b\d{5}-?\d{3}\b", pergunta)
        uf = re.search(r"\b(SP|RJ|MG|ES|PR|SC|RS|DF|GO|MT|MS|BA|SE|AL|PE|PB|RN|CE|PI|MA|AM|PA|AC|RO|RR|AP|TO)\b", pergunta)
        if cep:
            chamar(consultar_cep, cep=cep.group(0))
        if uf:
            chamar(estimar_prazo_entrega, uf=uf.group(1), em_estoque=True)
    resumo = "\n".join(s.split("\n", 1)[1] if "\n" in s else s for s in saidas) or "Sem dados disponíveis neste modo."
    return {"resumo": resumo[:1200], "evidencias": saidas, "ferramentas": usadas}
