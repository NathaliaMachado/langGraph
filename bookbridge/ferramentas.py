"""Ferramentas do BookBridge (mesma lógica do projeto LangChain), agora reutilizadas pelos agentes especialistas do grafo.

Mudanças em relação ao projeto anterior:
- `registrar_pedido` deixou de ser ferramenta livre do LLM: o grafo propõe (`propor_pedido`) e um checkpoint humano
  (`interrupt`) autoriza antes de `efetivar_pedido` executar o POST irreversível.
- O modelo e os embeddings são obtidos de forma preguiçosa (`obter_llm`), para o pacote importar sem credenciais.
"""
import json
import os
import re
import threading
import time
import uuid
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore

import sqlite3 as _sqlite3

from .config import obter_embeddings, obter_llm
from .dados import SCHEMA_SQL, conexao_somente_leitura, garantir_banco
from .vetor import buscar_politicas_vetor

garantir_banco()


# --- APIs externas ---
COTACAO_CONTINGENCIA = 5.50

UF_REGIAO = {
    "SP": "Sudeste", "RJ": "Sudeste", "MG": "Sudeste", "ES": "Sudeste",
    "PR": "Sul", "SC": "Sul", "RS": "Sul",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "BA": "Nordeste", "SE": "Nordeste", "AL": "Nordeste", "PE": "Nordeste", "PB": "Nordeste",
    "RN": "Nordeste", "CE": "Nordeste", "PI": "Nordeste", "MA": "Nordeste",
    "AM": "Norte", "PA": "Norte", "AC": "Norte", "RO": "Norte", "RR": "Norte", "AP": "Norte", "TO": "Norte",
}


def _http_json(url: str, timeout: float = 8.0) -> Any:
    resposta = httpx.get(url, timeout=timeout, follow_redirects=True)
    resposta.raise_for_status()
    return resposta.json()


def obter_cotacao_usd_brl() -> Dict[str, Any]:
    fontes = [
        ("frankfurter.dev", "https://api.frankfurter.dev/v1/latest?base=USD&symbols=BRL",
         lambda j: (j["rates"]["BRL"], j["date"])),
        ("frankfurter.app", "https://api.frankfurter.app/latest?from=USD&to=BRL",
         lambda j: (j["rates"]["BRL"], j["date"])),
        ("open.er-api.com", "https://open.er-api.com/v6/latest/USD",
         lambda j: (j["rates"]["BRL"], j["time_last_update_utc"])),
    ]
    for nome, url, extrair in fontes:
        try:
            taxa, data = extrair(_http_json(url))
            return {"taxa": float(taxa), "data": str(data), "fonte": nome, "ao_vivo": True}
        except Exception:
            continue
    return {"taxa": COTACAO_CONTINGENCIA, "data": "indisponível", "fonte": "fallback-offline", "ao_vivo": False}


@tool
def cotacao_usd_brl(consulta: str = "USD/BRL") -> str:
    """Consulta em uma API pública externa a cotação atual do dólar americano (USD) em reais (BRL).
    Use sempre que for preciso converter preços do catálogo, que estão em USD, para reais.
    A entrada é ignorada; pode ser 'USD/BRL'."""
    dados = obter_cotacao_usd_brl()
    aviso = "" if dados["ao_vivo"] else " [AVISO: valor de contingência, API indisponível]"
    return f"Cotação USD/BRL: R$ {dados['taxa']:.4f} (data {dados['data']}, fonte {dados['fonte']}){aviso}"


def regiao_estimada_por_prefixo(cep_limpo: str) -> str:
    p = int(cep_limpo[:2])
    if p <= 39:
        return "Sudeste"
    if p <= 65:
        return "Nordeste"
    if p <= 69 or p == 77:
        return "Norte"
    if p <= 76 or p in (78, 79):
        return "Centro-Oeste"
    return "Sul"


def obter_endereco_por_cep(cep: str) -> Dict[str, Any]:
    cep_limpo = re.sub(r"\D", "", str(cep))
    if len(cep_limpo) != 8:
        return {"erro": "CEP inválido: informe 8 dígitos."}
    tentativas = [
        ("viacep", f"https://viacep.com.br/ws/{cep_limpo}/json/",
         lambda j: None if j.get("erro") else {"cidade": j["localidade"], "uf": j["uf"]}),
        ("brasilapi", f"https://brasilapi.com.br/api/cep/v1/{cep_limpo}",
         lambda j: {"cidade": j["city"], "uf": j["state"]}),
    ]
    for nome, url, extrair in tentativas:
        try:
            achado = extrair(_http_json(url))
            if achado:
                achado.update({"fonte": nome, "cep": cep_limpo, "ao_vivo": True})
                return achado
        except Exception:
            continue
    return {"cep": cep_limpo, "cidade": None, "uf": None, "regiao_estimada": regiao_estimada_por_prefixo(cep_limpo),
            "fonte": "fallback-offline", "ao_vivo": False}


@tool
def consultar_cep(cep: str) -> str:
    """Consulta em APIs públicas externas (ViaCEP, com BrasilAPI de reserva) a cidade e a UF de um CEP brasileiro.
    Use para descobrir a UF de destino antes de calcular o frete. A entrada é o CEP, com ou sem hífen."""
    d = obter_endereco_por_cep(cep)
    if "erro" in d:
        return d["erro"]
    if not d["ao_vivo"]:
        return (f"CEP {d['cep']}: API indisponível; região estimada pelo prefixo: {d['regiao_estimada']} "
                f"[AVISO: estimativa, UF não confirmada]")
    return f"CEP {d['cep']}: {d['cidade']}/{d['uf']} (região {UF_REGIAO.get(d['uf'], 'desconhecida')}, fonte {d['fonte']})"


# --- SQL somente leitura ---
PALAVRAS_PROIBIDAS_SQL = ("insert", "update", "delete", "drop", "alter", "create", "replace", "truncate",
                          "attach", "detach", "pragma", "vacuum", "reindex")


class ConsultaSQL(BaseModel):
    sql: str = Field(description="Uma única consulta SELECT válida para SQLite, sem ponto e vírgula no meio")
    raciocinio: str = Field(description="Uma frase explicando como a pergunta virou a consulta")


def validar_sql(sql: str) -> str:
    limpo = sql.strip().rstrip(";").strip()
    minusculo = limpo.lower()
    if ";" in limpo:
        raise ValueError("somente uma instrução é permitida")
    if not minusculo.startswith("select"):
        raise ValueError("somente consultas SELECT são permitidas")
    if "--" in limpo or "/*" in limpo:
        raise ValueError("comentários não são permitidos")
    for palavra in PALAVRAS_PROIBIDAS_SQL:
        if re.search(rf"\b{palavra}\b", minusculo):
            raise ValueError(f"palavra proibida: {palavra}")
    if "sqlite_" in minusculo:
        raise ValueError("tabelas internas do SQLite não são acessíveis")
    return limpo


def executar_sql_somente_leitura(sql: str, limite: int = 20) -> List[Dict[str, Any]]:
    limpo = validar_sql(sql)
    con = conexao_somente_leitura()
    try:
        linhas = con.execute(f"SELECT * FROM ({limpo}) LIMIT {int(limite)}").fetchall()
        return [dict(l) for l in linhas]
    finally:
        con.close()


PROMPT_TEXT_TO_SQL = ChatPromptTemplate.from_messages([
    ("system",
     "Você traduz perguntas em português para UMA consulta SQLite somente leitura.\n{schema}\n"
     "Regras: use apenas SELECT. Para buscar por título ou autor use LOWER(coluna) LIKE '%termo%' com o termo em minúsculas. "
     "Preços estão em USD na coluna preco_usd. estoque = 0 significa sem estoque nacional. "
     "Selecione somente as colunas necessárias para responder."),
    ("human", "{pergunta}"),
])


def text_to_sql(pergunta: str, tentativas: int = 2) -> Dict[str, Any]:
    gerador = obter_llm().with_structured_output(ConsultaSQL, method="function_calling")
    mensagens = PROMPT_TEXT_TO_SQL.format_messages(schema=SCHEMA_SQL, pergunta=pergunta)
    historico_erros: List[str] = []
    for tentativa in range(tentativas + 1):
        consulta = gerador.invoke(mensagens)
        try:
            linhas = executar_sql_somente_leitura(consulta.sql)
            return {"sql": consulta.sql, "linhas": linhas, "tentativas": tentativa + 1, "erros": historico_erros}
        except (ValueError, _sqlite3.Error) as erro:
            historico_erros.append(f"{consulta.sql} -> {erro}")
            mensagens = mensagens + [HumanMessage(
                content=f"A consulta anterior falhou: {erro}. SQL anterior: {consulta.sql}. Corrija e devolva uma nova consulta."
            )]
    return {"sql": None, "linhas": [], "tentativas": tentativas + 1, "erros": historico_erros}


@tool
def consultar_dados_sql(pergunta: str) -> str:
    """Responde perguntas sobre dados estruturados da BookBridge: catálogo (título, autor, categoria, preço em USD, estoque)
    e pedidos (cliente, status, data). Recebe a pergunta em português, converte em SQL somente leitura, executa e devolve
    o SQL usado e as linhas. Use para preço, disponibilidade, autor, categoria e situação de pedidos."""
    r = text_to_sql(pergunta)
    if r["sql"] is None:
        return "Não consegui montar uma consulta válida para essa pergunta. Erros: " + " | ".join(r["erros"])
    if not r["linhas"]:
        return f"SQL executado: {r['sql']}\nResultado: nenhum registro encontrado."
    return f"SQL executado: {r['sql']}\nResultado: {json.dumps(r['linhas'], ensure_ascii=False)}"


# --- Memória de longo prazo (privada por cliente) ---
_MEMORIA = {"store": None}


def _memoria_longa():
    if _MEMORIA["store"] is None:
        _MEMORIA["store"] = InMemoryVectorStore(embedding=obter_embeddings())
    return _MEMORIA["store"]


def registrar_memoria(cliente_id: str, fato: str, tipo: str = "preferencia") -> None:
    _memoria_longa().add_documents([Document(
        page_content=fato,
        metadata={"cliente_id": cliente_id, "tipo": tipo, "data": date.today().isoformat()},
    )])


def buscar_memoria(cliente_id: str, consulta: str, k: int = 3) -> List[Document]:
    return _memoria_longa().similarity_search(consulta, k=k, filter=lambda d: d.metadata.get("cliente_id") == cliente_id)


@tool
def gravar_preferencia(cliente_id: str, fato: str) -> str:
    """Grava na memória de longo prazo do cliente uma preferência ou fato duradouro dito por ele
    (forma de pagamento preferida, orçamento, área de interesse, endereço de entrega habitual).
    Use quando o cliente pedir para lembrar ou disser algo que valerá em sessões futuras."""
    registrar_memoria(cliente_id, fato)
    return f"Memorizado para o cliente {cliente_id}: {fato}"


@tool
def consultar_preferencias(cliente_id: str, consulta: str) -> str:
    """Busca na memória de longo prazo do cliente preferências e fatos de sessões anteriores.
    Use quando o cliente se referir ao passado ('como sempre', 'o que eu disse', 'minha preferência')."""
    achados = buscar_memoria(cliente_id, consulta)
    if not achados:
        return "Nenhuma memória encontrada para este cliente."
    return "\n".join(f"- [{d.metadata['data']}] {d.page_content}" for d in achados)


# --- Regras de domínio ---
TARIFA_FRETE_BRL = {"Sudeste": 19.90, "Sul": 24.90, "Centro-Oeste": 24.90, "Nordeste": 29.90, "Norte": 39.90}
LIMITE_FRETE_GRATIS_BRL = 250.00
SPREAD_CAMBIAL = 0.02


@tool
def calcular_preco_em_brl(valor_usd: float, cotacao: float) -> str:
    """Converte um valor em USD para reais (BRL) com a regra oficial da loja: valor_usd x cotação, mais spread de 2%.
    Use sempre esta ferramenta para contas de câmbio, com a cotação devolvida por cotacao_usd_brl; nunca calcule de cabeça."""
    oficial = obter_cotacao_usd_brl()["taxa"]
    if abs(cotacao - oficial) / oficial > 0.01:
        return (f"Cotação rejeitada: {cotacao:.4f} difere da cotação oficial atual ({oficial:.4f}). "
                f"Chame cotacao_usd_brl e repita o cálculo com o valor retornado.")
    bruto = valor_usd * cotacao
    final = bruto * (1 + SPREAD_CAMBIAL)
    return (f"US$ {valor_usd:.2f} x cotação {cotacao:.4f} = R$ {bruto:.2f}; "
            f"com spread de {SPREAD_CAMBIAL * 100:.0f}% = R$ {final:.2f}")


@tool
def calcular_frete(uf: str, subtotal_brl: float) -> str:
    """Calcula o frete em reais a partir da UF de destino (duas letras) e do subtotal dos livros em reais.
    Aplica a tarifa da região e a isenção para subtotal igual ou superior a R$ 250,00."""
    sigla = uf.strip().upper()
    regiao = UF_REGIAO.get(sigla)
    if regiao is None:
        return f"UF inválida: '{uf}'. Informe a sigla de duas letras, como RJ."
    tarifa = TARIFA_FRETE_BRL[regiao]
    if subtotal_brl >= LIMITE_FRETE_GRATIS_BRL:
        return (f"Região {regiao}; subtotal R$ {subtotal_brl:.2f} atinge o mínimo de R$ {LIMITE_FRETE_GRATIS_BRL:.2f}: "
                f"frete grátis (tarifa base R$ {tarifa:.2f}).")
    return (f"Região {regiao}; subtotal R$ {subtotal_brl:.2f} abaixo de R$ {LIMITE_FRETE_GRATIS_BRL:.2f}: "
            f"frete R$ {tarifa:.2f}. Faltam R$ {LIMITE_FRETE_GRATIS_BRL - subtotal_brl:.2f} para o frete grátis.")


PROMPT_RECOMENDACAO = ChatPromptTemplate.from_messages([
    ("system",
     "Você é consultor de leitura técnica da BookBridge. Recomende de 1 a 3 livros SOMENTE do catálogo abaixo, "
     "priorizando os que têm estoque, e justifique cada um em uma frase ligada ao perfil. Cite o preço em USD.\n\nCatálogo:\n{catalogo}"),
    ("human", "{perfil}"),
])


@tool
def recomendar_leitura(perfil_e_objetivo: str) -> str:
    """Recomenda livros do catálogo a partir do perfil e do objetivo de estudo do cliente, em linguagem natural.
    Ferramenta semântica: o resultado depende da interpretação do modelo sobre o catálogo."""
    linhas = executar_sql_somente_leitura("SELECT titulo, autor, categoria, preco_usd, estoque FROM livros", limite=50)
    catalogo = "\n".join(f"- {l['titulo']} ({l['autor']}; {l['categoria']}; US$ {l['preco_usd']:.2f}; estoque {l['estoque']})" for l in linhas)
    return (PROMPT_RECOMENDACAO | obter_llm() | StrOutputParser()).invoke({"catalogo": catalogo, "perfil": perfil_e_objetivo})


PEDIDOS_SERVICO: List[Dict[str, Any]] = []
ULTIMOS_PEDIDOS: Dict[Any, Any] = {}


# --- Microsserviço de pedidos e função serverless ---
JANELA_DUPLICIDADE_S = 600


class PedidosHandler(BaseHTTPRequestHandler):
    def log_message(self, formato, *args):
        pass

    def _responder(self, codigo: int, corpo: Dict[str, Any]) -> None:
        dados = json.dumps(corpo, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_POST(self):
        if self.path != "/pedidos":
            return self._responder(404, {"erro": "rota inexistente"})
        try:
            tamanho = int(self.headers.get("Content-Length", 0))
            carga = json.loads(self.rfile.read(tamanho) or b"{}")
            cliente, livro_id, quantidade = str(carga["cliente"]).strip(), int(carga["livro_id"]), int(carga["quantidade"])
        except (KeyError, ValueError, TypeError):
            return self._responder(400, {"erro": "payload inválido: cliente, livro_id e quantidade são obrigatórios"})
        if not cliente or quantidade <= 0:
            return self._responder(400, {"erro": "cliente vazio ou quantidade inválida"})
        con = conexao_somente_leitura()
        livro = con.execute("SELECT titulo, preco_usd, estoque FROM livros WHERE id = ?", (livro_id,)).fetchone()
        con.close()
        if livro is None:
            return self._responder(404, {"erro": f"livro {livro_id} não encontrado"})
        reservado = sum(p["quantidade"] for p in PEDIDOS_SERVICO if p["livro_id"] == livro_id)
        if quantidade > livro["estoque"] - reservado:
            return self._responder(409, {"erro": "estoque insuficiente", "estoque_disponivel": livro["estoque"] - reservado})
        pedido = {"id": 2000 + len(PEDIDOS_SERVICO) + 1, "cliente": cliente, "livro_id": livro_id, "titulo": livro["titulo"],
                  "quantidade": quantidade, "total_usd": round(livro["preco_usd"] * quantidade, 2), "status": "recebido"}
        PEDIDOS_SERVICO.append(pedido)
        self._responder(201, pedido)

    def do_GET(self):
        partes = self.path.strip("/").split("/")
        if len(partes) == 2 and partes[0] == "pedidos" and partes[1].isdigit():
            achado = next((p for p in PEDIDOS_SERVICO if p["id"] == int(partes[1])), None)
            return self._responder(200, achado) if achado else self._responder(404, {"erro": "pedido não encontrado"})
        self._responder(404, {"erro": "rota inexistente"})


def iniciar_servico_pedidos() -> str:
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), PedidosHandler)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{servidor.server_address[1]}"


def handler_estimar_prazo(evento: Dict[str, Any], contexto: Any = None) -> Dict[str, Any]:
    uf = str(evento.get("uf", "")).strip().upper()
    regiao = UF_REGIAO.get(uf)
    if regiao is None:
        return {"statusCode": 400, "body": json.dumps({"erro": f"UF inválida: {uf}"}, ensure_ascii=False)}
    em_estoque = bool(evento.get("em_estoque", True))
    faixa = (10, 15) if not em_estoque else ((2, 5) if regiao == "Sudeste" else (4, 8))
    corpo = {"uf": uf, "regiao": regiao, "em_estoque": em_estoque, "prazo_min_dias_uteis": faixa[0], "prazo_max_dias_uteis": faixa[1]}
    return {"statusCode": 200, "body": json.dumps(corpo, ensure_ascii=False)}


REGISTRO_FUNCOES_SERVERLESS = {"estimar-prazo-entrega": handler_estimar_prazo}


def invocar_funcao(nome: str, evento: Dict[str, Any]) -> Dict[str, Any]:
    return REGISTRO_FUNCOES_SERVERLESS[nome](evento, {"request_id": str(uuid.uuid4())})


@tool
def estimar_prazo_entrega(uf: str, em_estoque: bool = True) -> str:
    """Estima o prazo de entrega em dias úteis chamando a função serverless 'estimar-prazo-entrega'.
    Informe a UF de destino e se o livro tem estoque nacional (estoque maior que zero); sem estoque o prazo é de importação sob encomenda."""
    resposta = invocar_funcao("estimar-prazo-entrega", {"uf": uf, "em_estoque": em_estoque})
    corpo = json.loads(resposta["body"])
    if resposta["statusCode"] != 200:
        return f"Erro {resposta['statusCode']}: {corpo['erro']}"
    return (f"Prazo para {corpo['uf']} ({corpo['regiao']}), {'com' if corpo['em_estoque'] else 'sem'} estoque nacional: "
            f"{corpo['prazo_min_dias_uteis']} a {corpo['prazo_max_dias_uteis']} dias úteis.")




# ---------------------------------------------------------------------------------------------
# Serviço de pedidos (microsserviço HTTP local) e fluxo proposta -> autorização humana -> efetivação
# ---------------------------------------------------------------------------------------------
_SERVICO = {"url": None}


def url_servico_pedidos() -> str:
    """Sobe o microsserviço de pedidos na primeira chamada e devolve a URL base."""
    if _SERVICO["url"] is None:
        _SERVICO["url"] = iniciar_servico_pedidos()
    return _SERVICO["url"]


MARCADOR_PROPOSTA = "PROPOSTA_PEDIDO "


@tool
def propor_pedido(cliente: str, titulo_exato: str, quantidade: int) -> str:
    """Prepara a PROPOSTA de um pedido sem registrá-lo: valida título exato e estoque e devolve os dados.
    O registro real só acontece depois da autorização humana, fora desta ferramenta.
    Use quando o cliente quiser comprar. Informe o título exato do catálogo e a quantidade."""
    if quantidade <= 0:
        return "Quantidade inválida: informe um número inteiro positivo."
    titulo = titulo_exato.strip().lower().replace("'", "")
    achados = executar_sql_somente_leitura(
        f"SELECT id, titulo, preco_usd, estoque FROM livros WHERE LOWER(titulo) = '{titulo}'", limite=1)
    if not achados:
        return f"Título '{titulo_exato}' não encontrado no catálogo; consulte o título exato antes de propor o pedido."
    livro = achados[0]
    if quantidade > livro["estoque"]:
        return (f"Estoque nacional insuficiente para '{livro['titulo']}': disponível {livro['estoque']}, "
                f"pedido {quantidade}. O cliente pode ajustar a quantidade ou aguardar importação sob encomenda.")
    proposta = {"cliente": cliente.strip(), "livro_id": livro["id"], "titulo": livro["titulo"], "quantidade": quantidade,
                "total_usd": round(livro["preco_usd"] * quantidade, 2)}
    return (f"Proposta válida e AINDA NÃO registrada (aguarda autorização humana): {quantidade}x {livro['titulo']}, "
            f"total US$ {proposta['total_usd']:.2f}.\n{MARCADOR_PROPOSTA}{json.dumps(proposta, ensure_ascii=False)}")


def extrair_proposta(texto: str) -> Optional[Dict[str, Any]]:
    if MARCADOR_PROPOSTA not in texto:
        return None
    try:
        bruto = texto.split(MARCADOR_PROPOSTA, 1)[1].strip().split("\n")[0]
        return json.loads(bruto)
    except (ValueError, IndexError):
        return None


def efetivar_pedido(proposta: Dict[str, Any]) -> Dict[str, Any]:
    """Executa o POST /pedidos (ação irreversível). Só deve ser chamada após autorização humana."""
    chave = (proposta["cliente"].lower(), proposta["titulo"].lower(), int(proposta["quantidade"]))
    anterior = ULTIMOS_PEDIDOS.get(chave)
    if anterior and time.time() - anterior[0] < JANELA_DUPLICIDADE_S:
        return {"ok": False, "mensagem": f"Pedido idêntico já registrado (número {anterior[1]}); nada foi duplicado."}
    try:
        r = httpx.post(f"{url_servico_pedidos()}/pedidos", timeout=8.0,
                       json={"cliente": proposta["cliente"], "livro_id": proposta["livro_id"], "quantidade": proposta["quantidade"]})
    except httpx.HTTPError as erro:
        return {"ok": False, "mensagem": f"Serviço de pedidos indisponível: {erro}"}
    corpo = r.json()
    if r.status_code == 201:
        ULTIMOS_PEDIDOS[chave] = (time.time(), corpo["id"])
        return {"ok": True, "mensagem": (f"Pedido {corpo['id']} registrado (HTTP 201): {corpo['quantidade']}x {corpo['titulo']}, "
                                          f"total US$ {corpo['total_usd']:.2f}, status {corpo['status']}."), "pedido_id": corpo["id"]}
    return {"ok": False, "mensagem": f"Pedido recusado (HTTP {r.status_code}): {corpo.get('erro')}"}


@tool
def buscar_politicas(consulta: str) -> str:
    """Busca semântica nas políticas oficiais da BookBridge: frete e prazos de entrega, trocas, devoluções e estornos,
    pagamento, câmbio e tributos, fidelidade e atendimento. Retorna trechos com fonte e chunk.
    Use para qualquer regra, prazo, tarifa ou condição da loja; nunca responda regras de memória.
    Atenção: desistência ou arrependimento da compra (7 dias) e troca por defeito ou avaria (30 dias) são regras diferentes;
    na consulta, diga qual delas o cliente pergunta."""
    return buscar_politicas_vetor(consulta)


FERRAMENTAS_CATALOGO = [consultar_dados_sql, cotacao_usd_brl, calcular_preco_em_brl, recomendar_leitura,
                        gravar_preferencia, consultar_preferencias]
FERRAMENTAS_POLITICAS = [buscar_politicas]
FERRAMENTAS_LOGISTICA = [consultar_cep, calcular_frete, estimar_prazo_entrega, propor_pedido]
TODAS_FERRAMENTAS = FERRAMENTAS_CATALOGO + FERRAMENTAS_POLITICAS + FERRAMENTAS_LOGISTICA

