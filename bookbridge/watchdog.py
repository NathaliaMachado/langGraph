"""Watchdog de timeout com nova tentativa adaptativa (padrão da Aula 8).

Cada tentativa roda sob um limite de tempo e recebe um nível de instrução mais enxuto que o anterior
(base -> estrito -> mínimo). Se todas falharem, o chamador recebe um erro estruturado, nunca uma exceção solta:
o supervisor decide entre escalar para humano ou responder com segurança.
"""
import contextvars
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as TempoEsgotado
from typing import Any, Callable, Dict, List, Tuple

NIVEIS = ("base", "estrito", "minimo")
INSTRUCAO_NIVEL = {
    "base": "",
    "estrito": "ATENÇÃO: tentativa anterior falhou ou demorou. Use no máximo 3 chamadas de ferramenta e responda direto.",
    "minimo": "ÚLTIMA TENTATIVA: faça a menor consulta possível, uma única chamada de ferramenta, e devolva só o dado essencial.",
}

CONFIG = {"timeout_s": 60.0}
INJECAO: Dict[str, List[str]] = {}   # falhas injetadas de propósito para demonstrar a recuperação (apenas em demonstrações)


class FalhaEspecialista(Exception):
    pass


def injetar_falha(especialista: str, tipo: str = "timeout", vezes: int = 1) -> None:
    """Programa falhas artificiais ('timeout' ou 'erro') nas próximas execuções do especialista."""
    INJECAO.setdefault(especialista, []).extend([tipo] * vezes)


def limpar_injecoes() -> None:
    INJECAO.clear()


def aplicar_injecao(especialista: str) -> None:
    fila = INJECAO.get(especialista)
    if not fila:
        return
    tipo = fila.pop(0)
    if tipo == "timeout":
        time.sleep(CONFIG["timeout_s"] + 1.0)
    else:
        raise RuntimeError(f"falha injetada em {especialista}")


def com_watchdog(fn: Callable[[str], Any], nome: str, timeout_s: float = None, niveis: Tuple[str, ...] = NIVEIS):
    """Executa fn(nivel) com timeout; devolve (resultado, tentativas). Levanta FalhaEspecialista se todas falharem."""
    limite = timeout_s or CONFIG["timeout_s"]
    tentativas: List[dict] = []
    for nivel in niveis:
        inicio = time.time()
        executor = ThreadPoolExecutor(max_workers=1)
        contexto = contextvars.copy_context()
        futuro = executor.submit(contexto.run, fn, nivel)
        try:
            resultado = futuro.result(timeout=limite)
            tentativas.append({"nivel": nivel, "status": "ok", "segundos": round(time.time() - inicio, 2)})
            executor.shutdown(wait=False)
            return resultado, tentativas
        except TempoEsgotado:
            tentativas.append({"nivel": nivel, "status": "timeout", "segundos": round(time.time() - inicio, 2)})
        except Exception as erro:  # noqa: BLE001 - qualquer falha do especialista vira nova tentativa
            if type(erro).__name__ in ("GraphInterrupt", "GraphBubbleUp"):
                executor.shutdown(wait=False)
                raise
            tentativas.append({"nivel": nivel, "status": f"erro:{type(erro).__name__}", "detalhe": str(erro)[:160],
                               "segundos": round(time.time() - inicio, 2)})
        executor.shutdown(wait=False, cancel_futures=True)
    raise FalhaEspecialista(f"{nome}: todas as tentativas falharam {tentativas}")
