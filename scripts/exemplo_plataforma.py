"""Exemplo de cliente da LangGraph Platform (assistants, threads e runs).

Pré-requisito: `langgraph dev` rodando em http://localhost:2024 (veja o README). Este script é uma referência de uso do SDK:
confira a assinatura dos métodos na versão instalada de `langgraph-sdk`.
"""
import asyncio

from langgraph_sdk import get_client

URL = "http://localhost:2024"
PEDIDO = "Quero comprar 1 exemplar de Effective Java com entrega no CEP 20040-020. Pode fechar o pedido?"


async def main() -> None:
    client = get_client(url=URL)
    assistentes = await client.assistants.search(graph_id="bookbridge")
    assistente_id = assistentes[0]["assistant_id"]
    print("Assistant padrão:", assistente_id)

    thread = await client.threads.create()                      # uma conversa de cliente
    print("Thread:", thread["thread_id"])
    entrada = {"messages": [{"role": "user", "content": PEDIDO}], "cliente_id": "Ana Souza"}

    # Run 1: executa até o checkpoint humano. multitask_strategy="enqueue" = double-texting serializado.
    async for parte in client.runs.stream(thread["thread_id"], assistente_id, input=entrada, stream_mode="updates",
                                          multitask_strategy="enqueue"):
        print(parte.event, str(parte.data)[:140])

    estado = await client.threads.get_state(thread["thread_id"])
    pendencias = [i for t in estado.get("tasks", []) for i in t.get("interrupts", [])]
    print("\nPendências de autorização:", pendencias)

    if pendencias:                                             # Run 2: retoma com a decisão humana
        async for parte in client.runs.stream(thread["thread_id"], assistente_id, command={"resume": {"decisao": "aprovar"}},
                                              stream_mode="updates"):
            print(parte.event, str(parte.data)[:140])
    final = await client.threads.get_state(thread["thread_id"])
    print("\nResposta final:", final["values"].get("resposta_final"))


if __name__ == "__main__":
    asyncio.run(main())
