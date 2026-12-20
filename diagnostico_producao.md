## c09_preparar_compra (Plan-and-Execute)
- **Sintoma:** A execução terminou com GraphRecursionError (limite de 14 etapas) e o cliente ficou sem resposta.
- **Causa (vista no trace):** O executor chamou 7 ferramentas diferentes, uma por vez (consultar_dados_sql, consultar_cep, cotacao_usd_brl, calcular_preco_em_brl, calcular_frete, estimar_prazo_entrega, propor_pedido). Cada chamada gasta 2 etapas do grafo (modelo e tools); 7 chamadas somam 14, e o limite estourou no passo seguinte, que escreveria a resposta. Não havia laço: o orçamento de etapas era curto, agravado por 3 chamadas desnecessárias.
- **Correção:** Limite do executor elevado de 14 para 30 etapas; prompt do executor passou a exigir só as ferramentas necessárias ao passo; o estouro de limite agora marca o passo como incompleto, em vez de derrubar o atendimento.
- **Antes:** Erro GraphRecursionError no c09, sem resposta (trace com 45 execuções, 7,64 s).
- **Depois:** 0 erros nos 15 casos; c09 respondeu com corretude 1.0 (28,9 s, 21.665 tokens). trajetoria_sem_excesso segue em 0.0: o Plan-and-Execute ainda chama ferramentas além do necessário.
- **Trace:** https://smith.langchain.com/o/2fb248e3-92f2-4292-8721-8c3b761dfb45/a/bookbridge-langgraph/projects/p/cc2c52c4-e6a8-4b22-8bb5-f63e8594b38c?searchModel=%7B%22traceFilter%22%3A%22%5C%22GraphRecursionError%5C%22%22%7D&runview=traces&timeModel=%7B%22duration%22%3A%222d%22%7D&peek=01a286d3-846e-75bc-9eae-ec1fe59436e4&peeked_trace=01a286d3-846e-75bc-9eae-ec1fe59436e4&start_time=2026-12-18T01%3A45%3A38.670481Z&peek_project=cc2c52c4-e6a8-4b22-8bb5-f63e8594b38c

