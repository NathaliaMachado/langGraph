"""Arquiteturas de comparação para a avaliação (todas com a mesma interface `responder`):

- SistemaMonolito: UM agente ReAct com as 12 ferramentas (equivalente em LangGraph ao agente único do Projeto 1). É a linha de base.
- SistemaPlanExecute: planejador + executor passo a passo + síntese (alternativa cognitiva ao ReAct, Aula 2).
- SistemaHierarquico: supervisor ReAct que delega a especialistas encapsulados em `AgentTool` (redesenho da Aula 8).
- SistemaMultiagente: o grafo principal de `grafo.py` (Supervisor + subgrafos + auditor + HITL).

A linha de base e as alternativas NÃO têm auditor nem autorização humana: a comparação mede o efeito da coordenação.
Nenhuma delas registra pedidos (só `propor_pedido`), para que a avaliação não tenha efeitos colaterais.
"""
import json
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph

from langgraph.errors import GraphRecursionError

from .agentes import (ESPECIALISTAS, LIMITE_RECURSAO, construir_subgrafo, evidencias_das_mensagens, nomes_das_ferramentas)
from .config import obter_llm
from .ferramentas import TODAS_FERRAMENTAS
from .grafo import invocar, retomar

PROMPT_MONOLITO = (
    "Você é a Bia, atendente virtual da BookBridge, livraria de livros técnicos importados. Tom cordial, direto e preciso; nunca invente fatos. "
    "Use as ferramentas na ordem certa. Dados de livros e pedidos só valem se vierem de consultar_dados_sql; regras de frete, prazo, troca e "
    "pagamento só valem se vierem de buscar_politicas (cite a fonte entre colchetes, como [BB-FRETE-2026-V2]); converta USD em BRL com "
    "cotacao_usd_brl e calcular_preco_em_brl; calcule frete com calcular_frete e prazo com estimar_prazo_entrega; descubra a UF com consultar_cep. "
    "Para comprar, use propor_pedido (você não registra pedidos). Se faltar um dado, pergunte. Responda em português, em até 6 linhas, "
    "com valores em R$ ou US$. O cliente desta sessão é '{cliente_id}'."
)


class SistemaBase:
    nome = "base"

    def __init__(self) -> None:
        self.historicos: Dict[str, List[Any]] = {}

    def _historico(self, thread_id: str) -> List[Any]:
        return self.historicos.setdefault(thread_id, [])

    def responder(self, pergunta: str, thread_id: str, cliente_id: str = "cliente") -> Dict[str, Any]:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 1) Monólito ReAct
# ---------------------------------------------------------------------------------------------
class SistemaMonolito(SistemaBase):
    nome = "monolito_react"

    def __init__(self) -> None:
        super().__init__()
        self.grafo = construir_subgrafo(TODAS_FERRAMENTAS)

    def responder(self, pergunta, thread_id, cliente_id="cliente"):
        historico = self._historico(thread_id)
        entrada = [SystemMessage(content=PROMPT_MONOLITO.format(cliente_id=cliente_id)), *historico, HumanMessage(content=pergunta)]
        saida = self.grafo.invoke({"messages": entrada}, config={"recursion_limit": 24})["messages"]
        novas = saida[len(entrada):]
        resposta = saida[-1].content
        historico += [HumanMessage(content=pergunta), AIMessage(content=resposta)]
        return {"resposta": resposta, "especialistas": [], "sem_especialistas": True, "ferramentas": nomes_das_ferramentas(novas),
                "evidencias": evidencias_das_mensagens(novas)}


# ---------------------------------------------------------------------------------------------
# 1b) Especialista de políticas ISOLADO (componente da comparação LangGraph x CrewAI, notebook 5.4)
# ---------------------------------------------------------------------------------------------
class SistemaPoliticasLangGraph(SistemaBase):
    """O mesmo subgrafo ReAct usado pelo supervisor, sem supervisor, auditor ou guardrails: só o componente."""
    nome = "langgraph_politicas"

    def __init__(self) -> None:
        super().__init__()
        self.grafo = construir_subgrafo(ESPECIALISTAS["politicas"][1])

    def responder(self, pergunta, thread_id, cliente_id="Ana Souza"):
        entrada = [SystemMessage(content=ESPECIALISTAS["politicas"][0].format(cliente_id=cliente_id)),
                   HumanMessage(content=f"Pedido atual do cliente: {pergunta}")]
        saida = self.grafo.invoke({"messages": entrada}, config={"recursion_limit": LIMITE_RECURSAO})["messages"]
        novas = saida[len(entrada):]
        return {"resposta": saida[-1].content, "especialistas": ["politicas"], "ferramentas": nomes_das_ferramentas(novas),
                "evidencias": evidencias_das_mensagens(novas)}


# ---------------------------------------------------------------------------------------------
# 2) Plan-and-Execute
# ---------------------------------------------------------------------------------------------
LIMITE_EXECUTOR_PE = 30   # até 14 chamadas de ferramenta por passo do plano


class Plano(BaseModel):
    passos: List[str] = Field(description="De 1 a 4 passos curtos e executáveis, na ordem; vazio se não precisar de ferramentas")


class EstadoPE(TypedDict, total=False):
    pergunta: str
    historico: str
    cliente_id: str
    plano: List[str]
    resultados: List[str]
    evidencias: List[str]
    ferramentas: List[str]
    indice: int
    resposta: str


def construir_plan_execute():
    llm = obter_llm()
    executor = construir_subgrafo(TODAS_FERRAMENTAS)

    def planejar(state: EstadoPE) -> dict:
        plano = llm.with_structured_output(Plano, method="function_calling").invoke([
            SystemMessage(content="Você planeja o atendimento da BookBridge. Quebre o pedido do cliente em passos curtos e independentes "
                                  "(consultar catálogo, consultar política, converter preço, calcular frete, estimar prazo, propor pedido). "
                                  "Se for só uma saudação, devolva lista vazia."),
            HumanMessage(content=f"Histórico:\n{state.get('historico', '')}\n\nPedido: {state['pergunta']}")])
        return {"plano": plano.passos[:4], "indice": 0, "resultados": [], "evidencias": [], "ferramentas": []}

    def executar(state: EstadoPE) -> dict:
        passo = state["plano"][state["indice"]]
        anteriores = "\n".join(f"- {r}" for r in state.get("resultados", [])) or "(nada)"
        sistema = (PROMPT_MONOLITO.format(cliente_id=state.get("cliente_id", "cliente")) +
                   "\nExecute SOMENTE o passo indicado, usando os resultados anteriores quando necessário, e devolva o dado obtido em 2 linhas. "
                   "Use apenas as ferramentas estritamente necessárias para ESTE passo; não consulte dados que o passo não pede.")
        # Cada chamada de ferramenta consome 2 passos do grafo (modelo + tools): com 14, o executor só fazia 6 chamadas e ainda
        # precisava de 1 passo para escrever a resposta. Diagnosticado no trace do c09 (7 chamadas, erro GraphRecursionError).
        try:
            saida = executor.invoke({"messages": [SystemMessage(content=sistema), HumanMessage(
                content=f"Pedido original: {state['pergunta']}\nResultados anteriores:\n{anteriores}\n\nPASSO: {passo}")]},
                config={"recursion_limit": LIMITE_EXECUTOR_PE})["messages"]
        except GraphRecursionError:               # degradação segura: registra o passo como incompleto em vez de derrubar o atendimento
            return {"resultados": state.get("resultados", []) + [f"{passo} => PASSO_INCOMPLETO: limite de etapas atingido"],
                    "indice": state["indice"] + 1}
        return {"resultados": state.get("resultados", []) + [f"{passo} => {saida[-1].content}"],
                "evidencias": state.get("evidencias", []) + evidencias_das_mensagens(saida),
                "ferramentas": state.get("ferramentas", []) + nomes_das_ferramentas(saida), "indice": state["indice"] + 1}

    def seguir(state: EstadoPE) -> str:
        return "executar" if state["indice"] < len(state.get("plano", [])) else "sintetizar"

    def sintetizar(state: EstadoPE) -> dict:
        dados = "\n".join(state.get("resultados", [])) or "(sem consulta)"
        resposta = llm.invoke([SystemMessage(content=PROMPT_MONOLITO.format(cliente_id=state.get("cliente_id", "cliente")) +
                                             "\nResponda ao cliente usando SOMENTE os resultados abaixo.\nRESULTADOS:\n" + dados),
                               HumanMessage(content=state["pergunta"])])
        return {"resposta": resposta.content}

    b = StateGraph(EstadoPE)
    b.add_node("planejar", planejar)
    b.add_node("executar", executar)
    b.add_node("sintetizar", sintetizar)
    b.add_edge(START, "planejar")
    b.add_conditional_edges("planejar", seguir, {"executar": "executar", "sintetizar": "sintetizar"})
    b.add_conditional_edges("executar", seguir, {"executar": "executar", "sintetizar": "sintetizar"})
    b.add_edge("sintetizar", END)
    return b.compile()


class SistemaPlanExecute(SistemaBase):
    nome = "plan_and_execute"

    def __init__(self) -> None:
        super().__init__()
        self.grafo = construir_plan_execute()

    def responder(self, pergunta, thread_id, cliente_id="cliente"):
        historico = self._historico(thread_id)
        texto_hist = "\n".join(f"{'Cliente' if isinstance(m, HumanMessage) else 'Bia'}: {m.content}" for m in historico[-6:])
        estado = self.grafo.invoke({"pergunta": pergunta, "historico": texto_hist, "cliente_id": cliente_id}, config={"recursion_limit": 30})
        historico += [HumanMessage(content=pergunta), AIMessage(content=estado["resposta"])]
        return {"resposta": estado["resposta"], "especialistas": [], "sem_especialistas": True, "ferramentas": estado.get("ferramentas", []),
                "evidencias": estado.get("evidencias", []), "plano": estado.get("plano", [])}


# ---------------------------------------------------------------------------------------------
# 3) Hierárquico com AgentTool (agente delega a agente, com contenção de falhas na fronteira)
# ---------------------------------------------------------------------------------------------
class AgentTool:
    """Encapsula um especialista (LLM próprio, prompt de responsabilidade única) atrás de uma interface de ferramenta."""

    def __init__(self, nome: str, descricao: str, registro: Dict[str, list]) -> None:
        self.nome = nome
        self.descricao = descricao
        self.registro = registro
        self.cliente_id = "cliente"
        self.subgrafo = construir_subgrafo(ESPECIALISTAS[nome][1])

    def executar(self, pedido: str) -> str:
        try:
            prompt = ESPECIALISTAS[self.nome][0].format(cliente_id=self.cliente_id)
            saida = self.subgrafo.invoke({"messages": [SystemMessage(content=prompt), HumanMessage(content=pedido)]},
                                         config={"recursion_limit": LIMITE_RECURSAO})["messages"]
            self.registro["especialistas"].append(self.nome)
            self.registro["ferramentas"] += nomes_das_ferramentas(saida)
            self.registro["evidencias"] += evidencias_das_mensagens(saida)
            return saida[-1].content
        except Exception as erro:  # fronteira de falha: o supervisor recebe um erro estruturado, não uma exceção
            return json.dumps({"status": "SPECIALIST_ERROR", "specialist": self.nome, "error_type": type(erro).__name__,
                               "message": str(erro)[:200], "recommended_action": "ESCALATE_HUMAN_OR_BACKUP"}, ensure_ascii=False)

    def como_ferramenta(self) -> StructuredTool:
        return StructuredTool.from_function(func=self.executar, name=f"delegar_{self.nome}", description=self.descricao)


PROMPT_HIERARQUICO = (
    "Você é a Bia, supervisora do atendimento da BookBridge. Você não consulta dados sozinha: delegue aos especialistas com as ferramentas "
    "delegar_* e escreva a resposta final com base apenas no que eles retornarem. Passe a cada especialista um pedido completo e autocontido "
    "(inclua UF, subtotal em R$ ou título quando já souber). Compra: catálogo -> logística (proposta). Se um especialista devolver "
    "SPECIALIST_ERROR, diga que não conseguiu confirmar essa parte. Cite a fonte [BB-...] quando usar políticas. Português, até 6 linhas, "
    "valores em R$ ou US$. O cliente desta sessão é '{cliente_id}'."
)


class SistemaHierarquico(SistemaBase):
    nome = "hierarquico_agenttool"

    def __init__(self) -> None:
        super().__init__()
        self.registro: Dict[str, list] = {"especialistas": [], "ferramentas": [], "evidencias": []}
        descricoes = {
            "catalogo": "Delegue ao especialista de catálogo: livros, autores, preços, estoque, pedidos existentes, cotação e conversão USD->BRL, recomendação.",
            "politicas": "Delegue ao especialista de políticas: frete, prazos, trocas, devoluções, estornos, pagamento e fidelidade (com fonte).",
            "logistica": "Delegue ao especialista de logística: CEP/UF, frete, prazo de entrega e proposta de pedido.",
        }
        self.agent_tools = {n: AgentTool(n, descricoes[n], self.registro) for n in ESPECIALISTAS}
        self.grafo = construir_subgrafo([t.como_ferramenta() for t in self.agent_tools.values()])

    def responder(self, pergunta, thread_id, cliente_id="cliente"):
        for t in self.agent_tools.values():
            t.cliente_id = cliente_id
        for k in self.registro:
            self.registro[k].clear()
        historico = self._historico(thread_id)
        entrada = [SystemMessage(content=PROMPT_HIERARQUICO.format(cliente_id=cliente_id)), *historico, HumanMessage(content=pergunta)]
        saida = self.grafo.invoke({"messages": entrada}, config={"recursion_limit": 24})["messages"]
        resposta = saida[-1].content
        historico += [HumanMessage(content=pergunta), AIMessage(content=resposta)]
        return {"resposta": resposta, "especialistas": list(dict.fromkeys(self.registro["especialistas"])),
                "ferramentas": list(self.registro["ferramentas"]), "evidencias": list(self.registro["evidencias"])}


# ---------------------------------------------------------------------------------------------
# 4) Adaptador do grafo principal (Supervisor + subgrafos + auditor + HITL)
# ---------------------------------------------------------------------------------------------
class SistemaMultiagente(SistemaBase):
    nome = "supervisor_subgrafos"

    def __init__(self, grafo, decisao_hitl: str = "rejeitar") -> None:
        super().__init__()
        self.grafo = grafo
        self.decisao_hitl = decisao_hitl      # na avaliação, nada é registrado de verdade

    def responder(self, pergunta, thread_id, cliente_id="cliente"):
        r = invocar(self.grafo, pergunta, thread_id, cliente_id)
        pausou = r["pendente_autorizacao"] is not None
        if pausou:
            r = retomar(self.grafo, thread_id, self.decisao_hitl)
        return {"resposta": r["resposta"], "especialistas": r["especialistas"], "ferramentas": r["ferramentas"],
                "evidencias": r["evidencias"], "pausou_para_autorizacao": pausou, "auditoria": r["auditoria"],
                "guardrails": r["guardrails"], "escalar_humano": r["escalar_humano"], "decisoes": r["decisoes"]}
