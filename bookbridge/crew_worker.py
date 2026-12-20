"""Processo isolado do CrewAI (roda no ambiente virtual separado; NÃO importa o pacote bookbridge).

Protocolo (JSON por linha): a 1ª linha recebida é a configuração {"instrucoes", "url_ferramenta"}; depois, uma linha por pergunta
{"pergunta"}. Cada resposta sai em uma linha com o prefixo @@RESULT@@. A ferramenta de busca é a MESMA do LangGraph: ela chama,
por HTTP local, o servidor que o notebook mantém (ver `crew_poc.ServidorFerramenta`).
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

SAIDA = sys.stdout            # o CrewAI imprime no stdout; guardamos o canal real do protocolo
sys.stdout = sys.stderr
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
PREFIXO = "@@RESULT@@"


def construir_agente(instrucoes: str, url_ferramenta: str):
    from crewai import Agent, LLM
    from crewai.tools import tool

    @tool("buscar_politicas")
    def buscar_politicas(consulta: str) -> str:
        """Busca semântica nas políticas oficiais da BookBridge (frete, trocas, pagamento, fidelidade). Devolve trechos com fonte."""
        with urllib.request.urlopen(url_ferramenta + "?" + urllib.parse.urlencode({"consulta": consulta}), timeout=60) as r:
            return r.read().decode("utf-8")

    return Agent(role="Especialista em políticas da BookBridge", goal="Responder dúvidas sobre as regras da loja usando a busca de políticas.",
                 backstory=instrucoes, tools=[buscar_politicas], llm=LLM(model="openai/gpt-4o-mini", temperature=0),
                 allow_delegation=False, verbose=False)


def executar(agente, pergunta: str) -> dict:
    from crewai import Crew, Process, Task
    tarefa = Task(description=f"Pedido atual do cliente: {pergunta}", expected_output="Resposta ao cliente com valores e fonte [BB-...].", agent=agente)
    crew = Crew(agents=[agente], tasks=[tarefa], process=Process.sequential, verbose=False)
    inicio = time.time()
    resultado = crew.kickoff()
    uso = getattr(crew, "usage_metrics", None)
    return {"resposta": str(getattr(resultado, "raw", resultado)), "tokens": int(getattr(uso, "total_tokens", 0) or 0),
            "tempo_interno_s": round(time.time() - inicio, 2)}


def principal() -> None:
    config = json.loads(sys.stdin.readline())
    agente = construir_agente(config["instrucoes"], config["url_ferramenta"])
    print(PREFIXO + json.dumps({"pronto": True}), file=SAIDA, flush=True)
    for linha in sys.stdin:
        if not linha.strip():
            continue
        try:
            saida = executar(agente, json.loads(linha)["pergunta"])
        except Exception as erro:
            saida = {"erro": f"{type(erro).__name__}: {erro}"[:300]}
        print(PREFIXO + json.dumps(saida, ensure_ascii=False), file=SAIDA, flush=True)


if __name__ == "__main__":
    principal()
