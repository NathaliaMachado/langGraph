"""Troca A2A (Agent2Agent) e negociação assíncrona no padrão Contract-Net, em simulação local.

O que é real aqui: o formato do Agent Card (nome, descrição, URL, habilidades, capacidades) e o fluxo anunciar -> propostas
concorrentes com timeout -> adjudicar -> recusar os demais. O que é simulado: o transporte HTTP entre processos, pois as
transportadoras rodam no mesmo processo (asyncio). Com o SDK oficial (`pip install "a2a-sdk[http-server]"`) cada `AgenteRemoto`
viraria um servidor que publica o card em `/.well-known/agent.json`; o contrato abaixo permaneceria o mesmo.

Escopo: o serviço de entrega EXPRESSA é opcional e ortogonal à política de frete da loja (que continua sendo a de `calcular_frete`),
por isso a negociação não alimenta o grafo principal: é demonstrada em separado.
"""
import asyncio
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AgentCard:
    name: str
    description: str
    url: str
    version: str = "1.0.0"
    skills: List[Dict[str, Any]] = field(default_factory=list)
    capabilities: Dict[str, Any] = field(default_factory=lambda: {"streaming": False, "pushNotifications": False})
    defaultInputModes: List[str] = field(default_factory=lambda: ["application/json"])
    defaultOutputModes: List[str] = field(default_factory=lambda: ["application/json"])


CARD_BOOKBRIDGE_LOGISTICA = AgentCard(
    name="BookBridge Logística", description="Cotação de frete, prazo e preparação de pedidos da BookBridge.",
    url="http://localhost:2024/a2a/logistica",
    skills=[{"id": "calcular_frete", "name": "Calcular frete", "description": "Frete por UF e subtotal em R$", "tags": ["frete"]},
            {"id": "estimar_prazo", "name": "Estimar prazo", "description": "Prazo em dias úteis por UF", "tags": ["prazo"]},
            {"id": "contratar_entrega_expressa", "name": "Contratar entrega expressa", "description": "Negocia com transportadoras",
             "tags": ["negociacao", "contract-net"]}])


@dataclass
class Proposta:
    agente: str
    preco_brl: float
    prazo_dias_uteis: int
    observacao: str = ""


class AgenteRemoto:
    """Transportadora que responde a uma tarefa de entrega com uma proposta (ou falha/atrasa, para testar a negociação)."""

    def __init__(self, card: AgentCard, tarifa_base: float, prazo_base: int, latencia_s: float = 0.2, falha: bool = False) -> None:
        self.card = card
        self.tarifa_base = tarifa_base
        self.prazo_base = prazo_base
        self.latencia_s = latencia_s
        self.falha = falha

    async def propor(self, tarefa: Dict[str, Any]) -> Proposta:
        await asyncio.sleep(self.latencia_s + random.random() * 0.05)
        if self.falha:
            raise ConnectionError(f"{self.card.name} indisponível")
        fator = 1.0 + (0.15 if tarefa["uf"] in ("AM", "PA", "AC", "RO", "RR", "AP", "TO") else 0.0)
        return Proposta(self.card.name, round(self.tarifa_base * fator, 2), self.prazo_base + (2 if fator > 1 else 0))


def transportadoras_demo(com_falha: bool = False, com_lenta: bool = False) -> List[AgenteRemoto]:
    def card(nome: str) -> AgentCard:
        return AgentCard(name=nome, description=f"Agente de {nome}", url=f"https://{nome.lower().replace(' ', '')}.exemplo/a2a",
                         skills=[{"id": "cotar_entrega", "name": "Cotar entrega", "description": "Propõe preço e prazo", "tags": ["entrega"]}])
    return [AgenteRemoto(card("RapidoLog"), 39.90, 2, 0.15), AgenteRemoto(card("EconomiaExpress"), 29.90, 5, 0.25, falha=com_falha),
            AgenteRemoto(card("LentaCargo"), 24.90, 7, 3.0 if com_lenta else 0.3)]


def pontuar(p: Proposta, peso_prazo: float = 4.0) -> float:
    """Menor é melhor: preço em R$ + custo de cada dia útil de espera."""
    return p.preco_brl + peso_prazo * p.prazo_dias_uteis


async def contract_net(tarefa: Dict[str, Any], agentes: List[AgenteRemoto], timeout_s: float = 1.0) -> Dict[str, Any]:
    """Anuncia a tarefa, coleta propostas em paralelo (com timeout por agente), adjudica a melhor e registra o resto."""
    async def pedir(a: AgenteRemoto):
        try:
            return a.card.name, await asyncio.wait_for(a.propor(tarefa), timeout=timeout_s)
        except asyncio.TimeoutError:
            return a.card.name, "timeout"
        except Exception as erro:
            return a.card.name, f"erro: {erro}"

    respostas = await asyncio.gather(*(pedir(a) for a in agentes))
    propostas = [r for _, r in respostas if isinstance(r, Proposta)]
    descartadas = {n: r for n, r in respostas if not isinstance(r, Proposta)}
    if not propostas:
        return {"status": "sem_propostas", "descartadas": descartadas, "tarefa": tarefa}
    vencedora = min(propostas, key=pontuar)
    return {"status": "adjudicada", "vencedora": asdict(vencedora), "pontuacao": round(pontuar(vencedora), 2),
            "propostas": [asdict(p) for p in propostas], "descartadas": descartadas, "tarefa": tarefa}


def descobrir_cards(agentes: List[AgenteRemoto]) -> List[dict]:
    """Equivalente a GET /.well-known/agent.json em cada agente remoto."""
    return [asdict(a.card) for a in agentes]
