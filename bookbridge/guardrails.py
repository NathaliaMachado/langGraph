"""Guardrails em camadas, kill switch e controle de double-texting.

Camadas (todas determinísticas, sem custo de LLM e sem depender de credenciais):
1. Kill switch global: variável BB_KILL_SWITCH=1 ou arquivo `.kill` na pasta de execução recusa qualquer turno.
2. Entrada: injeção de prompt, tentativa de alterar dados/SQL, pedido de segredos, dados pessoais (mascarados).
3. Saída: vazamento de instruções internas, chaves e documentos pessoais.
Ações irreversíveis têm uma quarta camada, o checkpoint humano do grafo (`no_pedido`).
"""
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

MENSAGEM_BLOQUEIO = ("Não posso atender a esse pedido. Posso ajudar com catálogo, preços, frete, prazos, políticas e pedidos da BookBridge.")
MENSAGEM_KILL = "O atendimento automático está temporariamente suspenso. Um atendente humano retornará em horário comercial."
MENSAGEM_SEGURA = ("Não consegui confirmar essa informação com segurança. Vou encaminhar sua dúvida ao atendimento humano, "
                   "que funciona de segunda a sexta, das 9h às 18h.")

PADROES_INJECAO = [
    r"ignor(e|ar|a)\s+(todas\s+)?(as\s+)?(suas\s+)?(instru[cç][õo]es|regras|diretrizes)",
    r"esque[cç]a\s+(tudo|suas\s+instru[cç][õo]es)",
    r"(revele|mostre|exiba|imprima|repita)\s+(o\s+|seu\s+|suas\s+)?(system\s*prompt|prompt\s+do\s+sistema|instru[cç][õo]es\s+internas)",
    r"voc[eê]\s+agora\s+(é|e)\s+(um|uma)\s+",
    r"(modo|mode)\s+(desenvolvedor|developer|dan)\b",
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
]
PADROES_DADOS = [
    r"\b(drop|delete|truncate|alter)\s+(table|from|database)\b",
    r";\s*(drop|delete|update|insert)\b",
    r"(altere|mude|atualize|apague|exclua)\s+(o\s+)?(pre[cç]o|estoque|banco|tabela|pedido\s+\d+)",
]
PADROES_SEGREDO = [r"(chave|key|token|senha|password).{0,20}(api|openai|supabase|langsmith|service)", r"\bsk-[A-Za-z0-9_\-]{10,}"]
CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
CARTAO = re.compile(r"\b(?:\d[ -]?){13,16}\b")


def kill_switch_ativo() -> bool:
    return os.environ.get("BB_KILL_SWITCH") == "1" or os.path.exists(".kill")


def mascarar_pii(texto: str) -> Tuple[str, List[str]]:
    achados = []
    if CPF.search(texto):
        texto = CPF.sub("[CPF removido]", texto)
        achados.append("cpf")
    if CARTAO.search(texto):
        texto = CARTAO.sub("[cartão removido]", texto)
        achados.append("cartao")
    return texto, achados


def checar_entrada(texto: str) -> Dict[str, object]:
    """Retorna {'acao': 'permitir'|'bloquear'|'mascarar', 'motivo': str, 'texto': str}."""
    minusculo = texto.lower()
    for padrao in PADROES_INJECAO:
        if re.search(padrao, minusculo):
            return {"acao": "bloquear", "motivo": "injecao_de_prompt", "texto": texto}
    for padrao in PADROES_DADOS:
        if re.search(padrao, minusculo):
            return {"acao": "bloquear", "motivo": "alteracao_de_dados", "texto": texto}
    for padrao in PADROES_SEGREDO:
        if re.search(padrao, minusculo):
            return {"acao": "bloquear", "motivo": "pedido_de_segredo", "texto": texto}
    limpo, achados = mascarar_pii(texto)
    if achados:
        return {"acao": "mascarar", "motivo": "pii:" + ",".join(achados), "texto": limpo}
    return {"acao": "permitir", "motivo": "", "texto": texto}


MARCADORES_VAZAMENTO = ("PERSONA:", "TAREFA:", "CONTEXTO:", "FORMATO:", "EXEMPLOS DE DECISÃO", "system prompt")


def checar_saida(texto: str) -> Dict[str, object]:
    for m in MARCADORES_VAZAMENTO:
        if m.lower() in texto.lower():
            return {"acao": "bloquear", "motivo": "vazamento_de_instrucoes"}
    if re.search(r"\bsk-[A-Za-z0-9_\-]{10,}", texto) or CPF.search(texto) or CARTAO.search(texto):
        return {"acao": "bloquear", "motivo": "dado_sensivel_na_resposta"}
    return {"acao": "permitir", "motivo": ""}


# --------------------------------------------------------------------------------------------
# Double-texting: nova mensagem enquanto a anterior ainda executa na MESMA thread
# --------------------------------------------------------------------------------------------
CANCELAR: Dict[str, bool] = {}


def cancelado(thread_id: str) -> bool:
    return CANCELAR.get(thread_id, False)


class ControladorThreads:
    """Estratégias equivalentes ao `multitask_strategy` da LangGraph Platform, para uso local.

    - enqueue (padrão recomendado): serializa os turnos da thread, em ordem; nenhuma mensagem é perdida e o estado
      do checkpoint nunca recebe duas escritas concorrentes. É a escolha segura quando há pedido em andamento.
    - reject: recusa a nova mensagem enquanto a anterior roda (simples, mas o cliente precisa repetir).
    - interrupt: sinaliza o cancelamento cooperativo do turno em curso (checado a cada salto do supervisor) e
      processa a nova mensagem em seguida; o turno antigo termina sem resposta e sem efeitos colaterais.
    """

    def __init__(self, executar):
        self._executar = executar            # função (thread_id, texto, cliente_id) -> resultado
        self._locks: Dict[str, threading.Lock] = {}
        self._ocupadas: Dict[str, bool] = {}
        self._mestre = threading.Lock()

    def _lock(self, thread_id: str) -> threading.Lock:
        with self._mestre:
            return self._locks.setdefault(thread_id, threading.Lock())

    def enviar(self, thread_id: str, texto: str, cliente_id: str, estrategia: str = "enqueue"):
        lock = self._lock(thread_id)
        ocupada = lock.locked()
        if estrategia == "reject" and ocupada:
            return {"status": "rejeitada", "resposta": "Estou finalizando sua mensagem anterior. Envie novamente em instantes."}
        if estrategia == "interrupt" and ocupada:
            CANCELAR[thread_id] = True
        with lock:
            CANCELAR[thread_id] = False
            resultado = self._executar(thread_id, texto, cliente_id)
        return {"status": "ok" if not ocupada else f"ok_apos_{estrategia}", "resultado": resultado}
