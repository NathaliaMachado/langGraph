"""Chat de terminal. Mostra a trilha de decisões do supervisor, pede autorização para registrar pedidos e aceita /sair."""
import sys
import uuid

from .config import configurar, resumo_ambiente
from .grafo import construir_grafo, invocar, retomar


def imprimir(r: dict, mostrar_trilha: bool = True) -> None:
    if mostrar_trilha and r.get("decisoes"):
        print("  trilha:", " | ".join(r["decisoes"]))
    if r.get("especialistas"):
        print("  especialistas:", ", ".join(r["especialistas"]), "| ferramentas:", ", ".join(r.get("ferramentas", [])))
    if r.get("guardrails"):
        print("  guardrails:", ", ".join(r["guardrails"]))
    if r.get("resposta"):
        print(f"\nBia: {r['resposta']}\n")


def main() -> None:
    configurar(interativo=True)
    print({k: v for k, v in resumo_ambiente().items()})
    grafo = construir_grafo()
    thread = f"cli-{uuid.uuid4().hex[:6]}"
    cliente = input("Seu nome (cliente): ").strip() or "cliente"
    print("Digite sua mensagem (/sair para encerrar).")
    while True:
        try:
            texto = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if texto in ("/sair", "sair"):
            break
        if not texto:
            continue
        r = invocar(grafo, texto, thread, cliente)
        while r["pendente_autorizacao"]:
            p = r["pendente_autorizacao"]["proposta"]
            print(f"\n[AUTORIZAÇÃO HUMANA] Registrar pedido: {p['quantidade']}x {p['titulo']} (US$ {p['total_usd']:.2f}) para {p['cliente']}?")
            decisao = "aprovar" if input("Aprovar? (s/n): ").strip().lower().startswith("s") else "rejeitar"
            r = retomar(grafo, thread, decisao)
        imprimir(r)
    print("Até logo!")


if __name__ == "__main__":
    sys.exit(main())
