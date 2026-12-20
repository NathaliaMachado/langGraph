"""Estado do grafo principal. Funciona como memória COMPARTILHADA (quadro-negro) entre supervisor e especialistas.

Memória privada: cada especialista roda em um subgrafo com `messages` próprias; esse raciocínio intermediário
(chamadas de ferramenta, rascunhos) NÃO volta ao estado do pai. Só o resumo (`resultados`) e as evidências sobem.
Memória de longo prazo por cliente fica em `ferramentas.gravar_preferencia` (privada ao cliente_id).

Reducers com reinício: o checkpointer persiste o estado entre turnos da mesma thread, então os acumuladores
precisam ser zerados a cada turno. O nó de entrada envia o marcador RESET, consumido pelos reducers abaixo.
"""
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages

RESET = "__reset__"


def acumular(atual: Optional[List[Any]], novo: Optional[List[Any]]) -> List[Any]:
    novo = list(novo or [])
    if novo and novo[0] == RESET:
        return novo[1:]
    return [x for x in (atual or []) if x != RESET] + novo


def mesclar(atual: Optional[Dict[str, Any]], novo: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    novo = dict(novo or {})
    if novo.pop(RESET, False):
        return novo
    return {**{k: v for k, v in (atual or {}).items() if k != RESET}, **novo}


# Algumas versões do LangGraph gravam o PRIMEIRO valor de um canal sem passar pelo reducer; por isso toda leitura
# do estado passa por estes acessores, que descartam o marcador de reinício.
def lista(state: dict, chave: str) -> List[Any]:
    return [x for x in (state.get(chave) or []) if x != RESET]


def dicionario(state: dict, chave: str) -> Dict[str, Any]:
    return {k: v for k, v in (state.get(chave) or {}).items() if k != RESET}


class BBState(TypedDict, total=False):
    messages: Annotated[list, add_messages]          # conversa (humano + resposta final), persistida pelo checkpointer
    cliente_id: str                                  # nome do cliente nesta sessão
    resultados: Annotated[dict, mesclar]             # quadro-negro: especialista -> resumo
    evidencias: Annotated[list, acumular]            # saídas reais das ferramentas (insumo do auditor)
    concluidos: Annotated[list, acumular]            # especialistas já executados neste turno
    ferramentas_usadas: Annotated[list, acumular]
    decisoes: Annotated[list, acumular]              # trilha de decisões do supervisor
    falhas: Annotated[list, acumular]                # falhas de especialista (watchdog)
    proposta_pedido: Optional[dict]
    saltos: int
    resposta_final: str
    msg_id: str
    tentativas_reparo: int
    feedback_auditoria: str
    auditoria: dict
    escalar_humano: bool
    bloqueio: str
    guardrails: list


def zerar_turno() -> dict:
    """Atualização que reinicia os campos efêmeros de um turno."""
    return {
        "resultados": {RESET: True}, "evidencias": [RESET], "concluidos": [RESET], "ferramentas_usadas": [RESET],
        "decisoes": [RESET], "falhas": [RESET], "proposta_pedido": {}, "saltos": 0, "resposta_final": "",
        "msg_id": "", "tentativas_reparo": 0, "feedback_auditoria": "", "auditoria": {}, "escalar_humano": False,
        "bloqueio": "", "guardrails": [],
    }
