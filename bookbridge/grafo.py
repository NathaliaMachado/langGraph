"""Grafo principal do BookBridge multiagente (LangGraph).

Padrões nomeados (pattern-first):
- Agent Router + Supervisor: `no_supervisor` decide, a cada salto, o próximo especialista (roteamento condicional via `Command`).
- Blackboard: `BBState.resultados/evidencias` é o quadro-negro compartilhado; cada especialista lê o que os outros escreveram.
- Reflection: `no_auditar` reprova -> `no_compor` reescreve com o feedback (no máximo uma vez).
- Human-in-the-loop: `no_pedido` usa `interrupt()`; nenhuma ação irreversível sem autorização.
- Consenso ponderado: `auditor.consenso_ponderado` decide quando as camadas de verificação divergem.
- Watchdog + retry adaptativo: em `agentes.criar_no_especialista`.

Fluxo: entrada(guardrails) -> supervisor <-> {catalogo | politicas | logistica | pedido} -> compor -> auditar -> finalizar.
"""
import os
import sqlite3
import uuid
from typing import Any, Dict, Iterator, List, Literal, Optional

from pydantic import BaseModel, Field
from langchain_core.messages import (AIMessage, HumanMessage, RemoveMessage, SystemMessage, merge_message_runs,
                                     trim_messages)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agentes import ESPECIALISTAS, criar_no_especialista
from .auditor import auditar_resposta
from .config import obter_llm
from .estado import BBState, dicionario, lista, zerar_turno
from .ferramentas import efetivar_pedido
from .guardrails import (MENSAGEM_BLOQUEIO, MENSAGEM_KILL, MENSAGEM_SEGURA, cancelado, checar_entrada, checar_saida,
                         kill_switch_ativo)

JANELA_MENSAGENS = 12        # mensagens enviadas ao modelo (trim_messages)
LIMITE_ESTADO = 24           # acima disso o estado persistido é podado (RemoveMessage)
MAX_SALTOS = 5
MAX_REPAROS = 1

DESTINOS = Literal["catalogo", "politicas", "logistica", "pedido", "compor"]


# ---------------------------------------------------------------------------------------------
# Gestão de histórico: trim (janela), merge (mensagens seguidas do mesmo autor) e poda do estado
# ---------------------------------------------------------------------------------------------
def historico_para_modelo(mensagens: list) -> list:
    janela = trim_messages(mensagens, max_tokens=JANELA_MENSAGENS, token_counter=len, strategy="last",
                           start_on="human", include_system=False)
    return merge_message_runs(janela)


def podar_estado(mensagens: list, manter: int = JANELA_MENSAGENS) -> list:
    """Remove do estado persistido as mensagens antigas quando a conversa passa de LIMITE_ESTADO."""
    if len(mensagens) <= LIMITE_ESTADO:
        return []
    restantes = mensagens[-manter:]
    while restantes and not isinstance(restantes[0], HumanMessage):
        restantes = restantes[1:]
    manter_ids = {m.id for m in restantes}
    return [RemoveMessage(id=m.id) for m in mensagens if m.id not in manter_ids]


def ultima_pergunta(state: dict) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _thread(config: RunnableConfig) -> str:
    return (config or {}).get("configurable", {}).get("thread_id", "")


# ---------------------------------------------------------------------------------------------
# Nó 1: guardrails de entrada, kill switch, reinício do turno e poda de histórico
# ---------------------------------------------------------------------------------------------
def no_entrada(state: BBState, config: RunnableConfig) -> Command[Literal["supervisor", "__end__"]]:
    base = zerar_turno()
    if kill_switch_ativo():
        base.update({"messages": [AIMessage(content=MENSAGEM_KILL)], "resposta_final": MENSAGEM_KILL, "bloqueio": "kill_switch",
                     "guardrails": ["kill_switch"], "escalar_humano": True})
        return Command(update=base, goto=END)
    mensagens = state.get("messages", [])
    ultima = next((m for m in reversed(mensagens) if isinstance(m, HumanMessage)), None)
    texto = ultima.content if ultima and isinstance(ultima.content, str) else ""
    veredito = checar_entrada(texto)
    if veredito["acao"] == "bloquear":
        base.update({"messages": [AIMessage(content=MENSAGEM_BLOQUEIO)], "resposta_final": MENSAGEM_BLOQUEIO,
                     "bloqueio": str(veredito["motivo"]), "guardrails": [f"entrada:{veredito['motivo']}"]})
        return Command(update=base, goto=END)
    if veredito["acao"] == "mascarar" and ultima is not None:
        base["messages"] = [HumanMessage(content=veredito["texto"], id=ultima.id)]   # mesmo id: substitui a original
        base["guardrails"] = [f"entrada:{veredito['motivo']}"]
    podas = podar_estado(mensagens)
    if podas:
        base["messages"] = podas + base.get("messages", [])
    return Command(update=base, goto="supervisor")


# ---------------------------------------------------------------------------------------------
# Nó 2: supervisor (Agent Router)
# ---------------------------------------------------------------------------------------------
class Roteamento(BaseModel):
    proximo: DESTINOS = Field(description="Próximo agente a acionar")
    justificativa: str = Field(description="Uma frase explicando a escolha")


PROMPT_SUPERVISOR = (
    "Você é o supervisor do atendimento da BookBridge (livraria de livros técnicos importados). A cada passo escolha o PRÓXIMO agente:\n"
    "- catalogo: livros, autores, preço, estoque, pedidos existentes, cotação do dólar, conversão de preço, recomendação, preferências.\n"
    "- politicas: regras da loja (frete, prazos de entrega, trocas, devolução, estorno, pagamento, câmbio, fidelidade, atendimento).\n"
    "- logistica: CEP, UF, frete, prazo de entrega e preparação de um pedido (proposta).\n"
    "- pedido: SOMENTE quando a logística já preparou uma proposta de pedido e o cliente quer comprar; leva à autorização humana.\n"
    "- compor: quando já há dados suficientes, quando falta um dado que só o cliente pode dar (pergunte a ele), ou em saudações e conversa sem consulta.\n"
    "Regras: nunca repita um agente já concluído. Compra = catalogo (título, preço, estoque) -> logistica (frete e proposta) -> pedido. "
    "Se o cliente só pergunta preço ou regra, não prepare pedido. Se um agente informou 'ESPECIALISTA_INDISPONIVEL', vá para compor."
)

PALAVRAS = {
    "logistica": ["frete", "prazo", "entrega", "cep", "chega", "enviar", "envio", "rastre"],
    "politicas": ["troca", "devol", "arrepend", "pagamento", "pix", "boleto", "parcel", "política", "politica", "fidelidade",
                  "ponto", "estorno", "reembolso", "regra", "atendimento", "tribut", "imposto"],
    "catalogo": ["livro", "preço", "preco", "custa", "estoque", "autor", "cota", "dólar", "dolar", "recomend", "catálogo",
                 "catalogo", "pedido 1", "sugest", "quanto"],
}
GATILHOS_COMPRA = ["comprar", "quero ", "pedido", "encomendar", "fechar", "levar"]


def rotear_sem_llm(pergunta: str, concluidos: List[str], tem_proposta: bool) -> str:
    """Roteador por palavras-chave usado no modo sem credenciais e como reserva se o LLM falhar."""
    p = pergunta.lower()
    precisa = [n for n in ("catalogo", "politicas", "logistica") if any(k in p for k in PALAVRAS[n])]
    if any(g in p for g in GATILHOS_COMPRA):
        precisa = [n for n in ("catalogo", "logistica") if n not in precisa] + precisa
        precisa = list(dict.fromkeys(["catalogo", "logistica"] + precisa))
    for n in precisa:
        if n not in concluidos:
            return n
    if tem_proposta and "pedido" not in concluidos:
        return "pedido"
    return "compor"


def no_supervisor(state: BBState, config: RunnableConfig) -> Command[DESTINOS]:
    concluidos = lista(state, "concluidos")
    saltos = state.get("saltos", 0)
    tem_proposta = bool(state.get("proposta_pedido"))
    pergunta = ultima_pergunta(state)
    if cancelado(_thread(config)):
        return Command(update={"bloqueio": "cancelado", "decisoes": ["supervisor: turno cancelado (double-texting interrupt)"]}, goto=END)

    llm = obter_llm()
    justificativa = "roteamento por palavras-chave (modo sem credenciais)"
    proximo = None
    if llm is not None:
        resumo = "\n".join(f"- {k}: {v[:260]}" for k, v in dicionario(state, "resultados").items()) or "(nada ainda)"
        contexto = (f"Concluídos neste turno: {concluidos or 'nenhum'}\nProposta de pedido pronta: {'sim' if tem_proposta else 'não'}\n"
                    f"Resultados até agora:\n{resumo}")
        try:
            decisao = llm.with_structured_output(Roteamento, method="function_calling").invoke(
                [SystemMessage(content=PROMPT_SUPERVISOR + "\n\n" + contexto), *historico_para_modelo(state.get("messages", []))], config)
            proximo, justificativa = decisao.proximo, decisao.justificativa
        except Exception as erro:      # falha do roteador LLM: cai no roteador determinístico, sem derrubar o turno
            justificativa = f"roteador LLM falhou ({type(erro).__name__}); reserva por palavras-chave"
    if proximo is None:
        proximo = rotear_sem_llm(pergunta, concluidos, tem_proposta)

    # Regras duras (fail-safe) aplicadas por código, independentemente do LLM
    if proximo in concluidos:
        proximo, justificativa = "compor", f"{proximo} já concluído; sem repetição"
    if proximo == "pedido" and not tem_proposta:
        proximo, justificativa = ("logistica", "pedido exige proposta; preparar antes") if "logistica" not in concluidos else \
                                 ("compor", "sem proposta válida de pedido")
    if lista(state, "falhas"):
        proximo, justificativa = "compor", "especialista indisponível; responder com segurança"
    if saltos >= MAX_SALTOS:
        proximo, justificativa = "compor", "limite de saltos atingido"
    return Command(update={"saltos": saltos + 1, "decisoes": [f"supervisor -> {proximo}: {justificativa}"]}, goto=proximo)


# ---------------------------------------------------------------------------------------------
# Nó 3: pedido com autorização humana (interrupt/resume)
# ---------------------------------------------------------------------------------------------
def no_pedido(state: BBState, config: RunnableConfig) -> Command[Literal["supervisor"]]:
    proposta = state.get("proposta_pedido")
    if not proposta:
        return Command(update={"resultados": {"pedido": "Nenhuma proposta de pedido válida; nada foi registrado."}, "concluidos": ["pedido"]},
                       goto="supervisor")
    # Tudo antes do interrupt() é reexecutado na retomada: por isso este nó não faz chamadas caras antes dele.
    decisao = interrupt({
        "acao": "registrar_pedido",
        "pergunta": "Autoriza o registro deste pedido? A ação não pode ser desfeita automaticamente.",
        "proposta": proposta,
        "opcoes": ["aprovar", "rejeitar"],
    })
    valor = decisao.get("decisao") if isinstance(decisao, dict) else decisao
    if str(valor).strip().lower() in ("aprovar", "aprovado", "approved", "sim", "ok"):
        resultado = efetivar_pedido(proposta)
        texto = resultado["mensagem"]
        evidencia = f"[registrar_pedido(autorizado por humano)]\n{texto}"
        atualizacao = {"resultados": {"pedido": texto}, "evidencias": [evidencia], "concluidos": ["pedido"],
                       "ferramentas_usadas": ["registrar_pedido"], "decisoes": ["pedido: aprovado pelo humano e efetivado"]}
    else:
        texto = "Pedido NÃO registrado: a autorização humana foi negada."
        atualizacao = {"resultados": {"pedido": texto}, "evidencias": [f"[registrar_pedido(rejeitado)]\n{texto}"],
                       "concluidos": ["pedido"], "decisoes": ["pedido: rejeitado pelo humano"]}
    return Command(update=atualizacao, goto="supervisor")


# ---------------------------------------------------------------------------------------------
# Nó 4: compositor (resposta final em português, estilo da Bia)
# ---------------------------------------------------------------------------------------------
PROMPT_COMPOSICAO = (
    "PERSONA: Você é a Bia, atendente virtual da BookBridge, livraria de livros técnicos importados. Tom cordial, direto e preciso; "
    "você nunca inventa fatos.\n\n"
    "TAREFA: redigir a resposta final ao cliente usando EXCLUSIVAMENTE os dados dos especialistas abaixo. Se faltar um dado necessário, "
    "pergunte em vez de supor. Em saudações, apenas cumprimente.\n\n"
    "CONTEXTO: o cliente desta sessão é '{cliente_id}'. Preços do catálogo estão em USD; use somente valores que aparecem nos dados. "
    "Se um dado vier marcado como ESPECIALISTA_INDISPONIVEL, diga que não conseguiu confirmar essa parte e que o atendimento humano "
    "(segunda a sexta, 9h às 18h) pode ajudar. Se o resultado do pedido indicar que foi registrado, informe o número; se indicar que "
    "não foi registrado, explique o motivo. Nunca diga que registrou um pedido que não consta como registrado.\n\n"
    "FORMATO: português, no máximo 6 linhas (até 10 num resumo de pedido), valores com unidade (R$ ou US$). Ao usar regras de políticas, cite a fonte entre colchetes, "
    "por exemplo [BB-FRETE-2026-V2]. Reproduza prazos, valores e limites exatamente como constam nos dados, sem combinar prazos "
    "diferentes. Quando o frete for grátis, diga apenas isso. Num resumo de pedido, informe título, quantidade, subtotal em reais e frete. "
    "Não mencione ferramentas, agentes nem marcadores internos.\n\n"
    "DADOS DOS ESPECIALISTAS:\n{dados}"
)


def compor_sem_llm(resultados: Dict[str, str]) -> str:
    """Composição determinística (modo sem credenciais): converte '[Fonte: BB-X | ...]' em '[BB-X]' e limita a 5 linhas."""
    import re
    texto = "\n".join(v for v in resultados.values() if v)
    texto = re.sub(r"\[Fonte: (BB-[A-Z]+-\d{4}-V\d)[^\]]*\]", r"[\1]", texto)
    linhas = [l for l in texto.split("\n") if l.strip()]
    return "\n".join(linhas[:5]) or "Olá! Sou a Bia, da BookBridge. Como posso ajudar?"


def no_compor(state: BBState, config: RunnableConfig) -> dict:
    resultados = dicionario(state, "resultados")
    llm = obter_llm()
    msg_id = state.get("msg_id") or f"resp-{uuid.uuid4().hex[:12]}"
    if llm is None:
        texto = compor_sem_llm(resultados)
    else:
        dados = "\n".join(f"[{k}]\n{v}" for k, v in resultados.items()) or "(nenhum dado de especialista: conversa sem consulta)"
        sistema = PROMPT_COMPOSICAO.format(cliente_id=state.get("cliente_id", "cliente"), dados=dados)
        if state.get("feedback_auditoria"):
            sistema += ("\n\nCORREÇÃO OBRIGATÓRIA: a auditoria reprovou a versão anterior. Reescreva obedecendo ao FORMATO e usando só os dados. "
                        f"Problemas apontados: {state['feedback_auditoria']}")
        historico = [m for m in state.get("messages", []) if m.id != state.get("msg_id")]   # exclui o rascunho reprovado
        resposta = llm.invoke([SystemMessage(content=sistema), *historico_para_modelo(historico)], config)
        texto = resposta.content if isinstance(resposta.content, str) else str(resposta.content)
    return {"messages": [AIMessage(content=texto, id=msg_id)], "resposta_final": texto, "msg_id": msg_id}


# ---------------------------------------------------------------------------------------------
# Nó 5: auditor (verificação em 3 camadas + fidelidade + consenso) com reflexão
# ---------------------------------------------------------------------------------------------
def no_auditar(state: BBState, config: RunnableConfig) -> Command[Literal["compor", "finalizar"]]:
    relatorio = auditar_resposta(state.get("resposta_final", ""), lista(state, "evidencias"), lista(state, "concluidos"),
                                 dicionario(state, "resultados"))
    reparos = state.get("tentativas_reparo", 0)
    registro = {"auditoria": relatorio, "decisoes": [f"auditor: {'aprovada' if relatorio['aprovada'] else 'reprovada'} "
                                                        f"(reparo {reparos}/{MAX_REPAROS})"]}
    if relatorio["aprovada"]:
        return Command(update=registro, goto="finalizar")
    if reparos < MAX_REPAROS:
        registro.update({"tentativas_reparo": reparos + 1, "feedback_auditoria": " | ".join(relatorio["motivos"])[:900]})
        return Command(update=registro, goto="compor")
    registro["escalar_humano"] = True
    return Command(update=registro, goto="finalizar")


# ---------------------------------------------------------------------------------------------
# Nó 6: guardrail de saída e encaminhamento seguro
# ---------------------------------------------------------------------------------------------
def no_finalizar(state: BBState, config: RunnableConfig) -> dict:
    texto = state.get("resposta_final", "")
    registros = lista(state, "guardrails")
    escalar = bool(state.get("escalar_humano"))
    veredito = checar_saida(texto)
    if veredito["acao"] == "bloquear":
        registros.append(f"saida:{veredito['motivo']}")
        escalar = True
    if lista(state, "falhas"):
        escalar = True
    if escalar and (not state.get("auditoria", {}).get("aprovada", True) or veredito["acao"] == "bloquear"):
        texto = MENSAGEM_SEGURA
    # Confirmação determinística do pedido: não depende de o LLM citar o resultado do nó "pedido"
    pedido_txt = dicionario(state, "resultados").get("pedido", "")
    if pedido_txt:
        import re
        m = re.search(r"Pedido\s+(\d+)\s+registrado", pedido_txt)
        citado = (m.group(1) in texto) if m else (pedido_txt[:25] in texto)
        if not citado:
            texto = f"{texto}\n\n{pedido_txt}"
    return {"messages": [AIMessage(content=texto, id=state.get("msg_id") or f"resp-{uuid.uuid4().hex[:12]}")],
            "resposta_final": texto, "escalar_humano": escalar, "guardrails": registros}


# ---------------------------------------------------------------------------------------------
# Montagem
# ---------------------------------------------------------------------------------------------
def criar_checkpointer():
    """MemorySaver por padrão; SQLite quando BB_CHECKPOINT_DB está definido (persistência entre execuções)."""
    caminho = os.environ.get("BB_CHECKPOINT_DB")
    if caminho:
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
            return SqliteSaver(sqlite3.connect(caminho, check_same_thread=False))
        except ImportError:
            print("langgraph-checkpoint-sqlite não instalado; usando MemorySaver.")
    from langgraph.checkpoint.memory import MemorySaver
    return MemorySaver()


def construir_grafo(checkpointer: Any = "padrao"):
    """Compila o grafo. Passe checkpointer=None para LangGraph Platform/`langgraph dev`, que injetam o próprio."""
    if checkpointer == "padrao":
        checkpointer = criar_checkpointer()
    b = StateGraph(BBState)
    b.add_node("entrada", no_entrada)
    b.add_node("supervisor", no_supervisor)
    for nome in ESPECIALISTAS:
        b.add_node(nome, criar_no_especialista(nome))
        b.add_edge(nome, "supervisor")
    b.add_node("pedido", no_pedido)
    b.add_node("compor", no_compor)
    b.add_node("auditar", no_auditar)
    b.add_node("finalizar", no_finalizar)
    b.add_edge(START, "entrada")
    b.add_edge("compor", "auditar")
    b.add_edge("finalizar", END)
    return b.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------------------------
# Interface de uso: invocar, retomar após autorização, ler estado e transmitir eventos
# ---------------------------------------------------------------------------------------------
def configuracao(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}


def ler_resultado(grafo, thread_id: str) -> Dict[str, Any]:
    """Resumo do estado da thread: resposta, pendência de autorização humana, trilha e métricas de coordenação."""
    snap = grafo.get_state(configuracao(thread_id))
    v = snap.values or {}
    pendente = None
    for tarefa in getattr(snap, "tasks", []) or []:
        if getattr(tarefa, "interrupts", None):
            pendente = tarefa.interrupts[0].value
    return {
        "resposta": v.get("resposta_final", ""), "pendente_autorizacao": pendente, "especialistas": lista(v, "concluidos"),
        "ferramentas": lista(v, "ferramentas_usadas"), "decisoes": lista(v, "decisoes"), "auditoria": v.get("auditoria", {}),
        "guardrails": lista(v, "guardrails"), "falhas": lista(v, "falhas"), "escalar_humano": v.get("escalar_humano", False),
        "bloqueio": v.get("bloqueio", ""), "proposta_pedido": v.get("proposta_pedido") or None, "resultados": dicionario(v, "resultados"),
        "evidencias": lista(v, "evidencias"),
    }


def invocar(grafo, texto: str, thread_id: str, cliente_id: str = "cliente") -> Dict[str, Any]:
    entrada = {"messages": [HumanMessage(content=texto)], "cliente_id": cliente_id}
    grafo.invoke(entrada, configuracao(thread_id))
    return ler_resultado(grafo, thread_id)


def retomar(grafo, thread_id: str, decisao: str) -> Dict[str, Any]:
    """Retoma uma thread pausada em `interrupt()`. `decisao`: 'aprovar' ou 'rejeitar'."""
    grafo.invoke(Command(resume={"decisao": decisao}), configuracao(thread_id))
    return ler_resultado(grafo, thread_id)


def transmitir(grafo, texto: Optional[str], thread_id: str, cliente_id: str = "cliente", retomar_com: Optional[str] = None) -> Iterator[dict]:
    """Gera eventos de streaming: {'tipo': 'no', 'no': ...} a cada nó concluído e {'tipo': 'token', 'texto': ...} da resposta."""
    if retomar_com is not None:
        entrada: Any = Command(resume={"decisao": retomar_com})
    else:
        entrada = {"messages": [HumanMessage(content=texto)], "cliente_id": cliente_id}
    for modo, dado in grafo.stream(entrada, configuracao(thread_id), stream_mode=["updates", "messages"]):
        if modo == "updates":
            for no, atualizacao in dado.items():
                yield {"tipo": "interrupcao" if no == "__interrupt__" else "no", "no": no}
        elif modo == "messages":
            mensagem, meta = dado
            if meta.get("langgraph_node") == "compor" and getattr(mensagem, "content", ""):
                yield {"tipo": "token", "texto": mensagem.content}
