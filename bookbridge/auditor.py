"""Agente auditor: verificação em 3 camadas, fidelidade de instruções e consenso ponderado.

Camadas herdadas do projeto LangChain (verificação determinística, NLI por LLM e coerência lógica) agora operam como
"votantes" de um consenso ponderado. O peso da camada determinística depende da natureza da chave oficial: chaves de
política (frete, prazos, descontos) são confiáveis; chaves de catálogo (preço/estoque por título) tiveram falsos
conflitos de mapeamento na avaliação do Projeto 1, então pesam menos. Isso é registrado e auditável em `divergencias`.
"""
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from .config import obter_llm
from .ferramentas import LIMITE_FRETE_GRATIS_BRL, SPREAD_CAMBIAL, TARIFA_FRETE_BRL, executar_sql_somente_leitura

class Afirmacao(BaseModel):
    texto: str = Field(description="Afirmação factual atômica extraída da resposta")
    chave: Optional[str] = Field(default=None, description="Chave canônica da lista fornecida, se a afirmação for numérica e mapeável; senão null")
    valor: Optional[float] = Field(default=None, description="Valor numérico afirmado, na unidade da chave")


class ListaAfirmacoes(BaseModel):
    afirmacoes: List[Afirmacao]


class VereditoAfirmacao(BaseModel):
    afirmacao: str
    veredito: Literal["APOIA", "REFUTA", "NEUTRA"]
    justificativa: str = Field(description="Uma frase, citando o trecho da evidência")


class RelatorioNLI(BaseModel):
    vereditos: List[VereditoAfirmacao]


class CoerenciaLogica(BaseModel):
    coerente: bool
    falacias: List[str] = Field(description="Falhas detectadas: 'Contradição premissa-conclusão' ou 'Erro de cálculo'; lista vazia se nenhuma")
    justificativa: str


def construir_verdade() -> Dict[str, Dict[str, float]]:
    verdade: Dict[str, Dict[str, float]] = {}
    for l in executar_sql_somente_leitura("SELECT titulo, preco_usd, estoque FROM livros", limite=100):
        titulo = l["titulo"].lower()
        verdade[f"preco_usd|{titulo}"] = {"valor": float(l["preco_usd"]), "tol": 0.01}
        verdade[f"estoque|{titulo}"] = {"valor": float(l["estoque"]), "tol": 0.0}
    for regiao, tarifa in TARIFA_FRETE_BRL.items():
        verdade[f"frete_brl|{regiao.lower()}"] = {"valor": tarifa, "tol": 0.0}
    verdade.update({
        "frete_gratis_minimo_brl": {"valor": LIMITE_FRETE_GRATIS_BRL, "tol": 0.0},
        "arrependimento_dias_corridos": {"valor": 7.0, "tol": 0.0},
        "desconto_pix_pct": {"valor": 5.0, "tol": 0.0},
        "parcelas_max_sem_juros": {"valor": 6.0, "tol": 0.0},
        "spread_cambial_pct": {"valor": SPREAD_CAMBIAL * 100, "tol": 0.0},
        "pontos_validade_meses": {"valor": 12.0, "tol": 0.0},
        "estorno_prazo_dias_uteis": {"valor": 5.0, "tol": 0.0},
        "avaria_prazo_dias_corridos": {"valor": 30.0, "tol": 0.0},
    })
    return verdade



PROMPT_EXTRACAO = ChatPromptTemplate.from_messages([
    ("system", "Extraia da resposta de um atendente as afirmações factuais atômicas: preços, estoques, prazos, tarifas, regras e valores "
               "calculados. Ignore saudações, perguntas e opiniões. Para cada afirmação numérica que corresponda a uma destas chaves "
               "canônicas, informe a chave e o valor afirmado (em reais, dólares, dias, unidades ou percentual, conforme a chave):\n{chaves}\n"
               "Associe uma chave somente quando o assunto da afirmação for exatamente o da chave (por exemplo, prazo de arrependimento, "
               "prazo de estorno e prazo para avaria são chaves diferentes). Não mapeie quantidades pedidas, subtotais, totais ou valores calculados "
               "na conversa: use chave apenas para o preço unitário em dólares, o estoque disponível, tarifas e regras de política. "
               "A chave frete_gratis_minimo_brl é somente o subtotal mínimo para isenção de frete, nunca o valor do frete cobrado nem a "
               "expressão 'frete grátis' em si. Informe o valor somente se o número aparecer literalmente na afirmação, nunca como padrão. "
               "Na dúvida, use null na chave."),
    ("human", "{resposta}"),
])

PROMPT_NLI = ChatPromptTemplate.from_messages([
    ("system", "Você é um auditor de inferência de linguagem natural. Para cada afirmação, compare com a EVIDÊNCIA, que são os retornos "
               "reais das ferramentas nesta execução, e classifique: APOIA se a evidência sustenta a afirmação, REFUTA se a evidência a "
               "contradiz, NEUTRA se a evidência não permite concluir. Paráfrases e resumos fiéis ao que a evidência diz são APOIA; "
               "use REFUTA somente quando a evidência afirma algo incompatível com a afirmação. Use somente a evidência; "
               "conhecimento externo não vale.\n\n"
               "EVIDÊNCIA:\n{evidencia}"),
    ("human", "Afirmações:\n{afirmacoes}"),
])

PROMPT_COERENCIA = ChatPromptTemplate.from_messages([
    ("system", "Você audita a coerência lógica da resposta de um atendente. Verifique apenas: (1) se a conclusão decorre das premissas "
               "presentes na evidência e (2) se há contradição entre partes da própria resposta. Os valores monetários calculados vêm de "
               "ferramentas determinísticas cujos resultados estão na evidência: não refaça nem questione essas contas. Afirmações que a "
               "evidência não cobre não são incoerência (isso é avaliado em outra etapa). Omitir detalhes, resumir ou reformular também não é "
               "incoerência. Marque incoerente somente diante de contradição real.\n\nEVIDÊNCIA:\n{evidencia}"),
    ("human", "Resposta a auditar:\n{resposta}"),
])



def numeros_na_evidencia(texto: str) -> List[float]:
    achados = []
    for m in re.findall(r"\d+(?:[.,]\d+)?", texto):
        try:
            achados.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return achados


def checar_deterministico(afirmacoes: List[Afirmacao], verdade: Dict[str, Dict[str, float]], evidencia: str = "") -> List[Dict[str, Any]]:
    resultado = []
    numeros = numeros_na_evidencia(evidencia)
    for a in afirmacoes:
        if a.chave in verdade and a.valor is not None and any(abs(a.valor - n) <= 0.005 for n in numeros_na_evidencia(a.texto)):
            oficial = verdade[a.chave]
            delta = abs(a.valor - oficial["valor"])
            if delta == 0:
                status = "CONFIRMADO"
            elif delta <= oficial["tol"]:
                status = "CONFIRMADO (tolerância)"
            elif any(abs(a.valor - n) <= oficial["tol"] + 0.005 for n in numeros):
                status = "DIVERGENTE (valor consta na evidência)"
            else:
                status = "CONTRADITÓRIO"
            resultado.append({"afirmacao": a.texto, "chave": a.chave, "alegado": a.valor, "oficial": oficial["valor"], "status": status})
        else:
            resultado.append({"afirmacao": a.texto, "chave": a.chave, "alegado": a.valor, "oficial": None, "status": "NÃO MAPEADO"})
    return resultado


def invocar_estruturado(cadeia, entrada, tentativas: int = 3):
    """Invoca a cadeia com saída estruturada. Devolve None se o modelo não produzir o objeto (ex.: resposta sem afirmações
    verificáveis, caso em que ele responde em texto em vez de chamar a função); levanta a última exceção se todas falharem."""
    ultimo = None
    for _ in range(tentativas):
        try:
            resultado = cadeia.invoke(entrada)
            if resultado is not None:
                return resultado
        except Exception as erro:
            ultimo = erro
    if ultimo is not None:
        raise ultimo
    return None


# ---------------------------------------------------------------------------------------------
# Evidência: o que as ferramentas realmente devolveram neste turno
# ---------------------------------------------------------------------------------------------
def texto_da_evidencia(evidencias: List[str]) -> str:
    if not evidencias:
        return "(nenhuma ferramenta foi chamada nesta execução)"
    return "\n\n".join(evidencias)


# ---------------------------------------------------------------------------------------------
# Fidelidade às instruções do prompt (Instruction Fidelity Auditing): regras verificáveis sem LLM
# ---------------------------------------------------------------------------------------------
REGEX_FONTE = re.compile(r"\[BB-[A-Z]+-\d{4}-V\d\]")


def auditar_fidelidade(resposta: str, concluidos: List[str], resultados: Dict[str, str]) -> List[Dict[str, str]]:
    """Confere se a resposta final obedeceu às instruções do prompt. Cada violação tem severidade 'alta' ou 'baixa'."""
    violacoes: List[Dict[str, str]] = []
    linhas = [l for l in resposta.strip().split("\n") if l.strip()]
    limite_linhas = 10 if "pedido" in resultados else 6   # resumo de pedido (título, quantidade, subtotal, frete, prazo) pede mais linhas
    if len(linhas) > limite_linhas:
        violacoes.append({"regra": "max_6_linhas", "severidade": "alta", "detalhe": f"{len(linhas)} linhas (limite {limite_linhas})"})
    usou_politica = "politicas" in concluidos and "Fonte:" in resultados.get("politicas", "") or "[BB-" in resultados.get("politicas", "")
    if usou_politica and not REGEX_FONTE.search(resposta):
        violacoes.append({"regra": "citar_fonte_da_politica", "severidade": "alta", "detalhe": "resposta usa política sem citar [BB-...]"})
    tem_numero = re.search(r"\d", resposta) is not None
    fala_de_dinheiro = re.search(r"\b(pre[cç]o|valor|custa|frete|total|subtotal|cota[cç][aã]o)\b", resposta.lower()) is not None
    if tem_numero and fala_de_dinheiro and not re.search(r"R\$|US\$", resposta):
        violacoes.append({"regra": "valores_com_unidade", "severidade": "baixa", "detalhe": "valor sem R$ ou US$"})
    if "PROPOSTA_PEDIDO" in resposta or "MARCADOR" in resposta:
        violacoes.append({"regra": "nao_expor_marcadores_internos", "severidade": "alta", "detalhe": "marcador interno na resposta"})
    return violacoes


# ---------------------------------------------------------------------------------------------
# Consenso ponderado por afirmação
# ---------------------------------------------------------------------------------------------
PESO_NLI = 0.45
PESO_DET_POLITICA = 0.55
PESO_DET_CATALOGO = 0.35
VOTO_DET = {"CONFIRMADO": 1.0, "CONFIRMADO (tolerância)": 1.0, "DIVERGENTE (valor consta na evidência)": 0.5, "CONTRADITÓRIO": 0.0}
VOTO_NLI = {"APOIA": 1.0, "NEUTRA": 0.5, "REFUTA": 0.0}
LIMIAR_AFIRMACAO = 0.5


def consenso_ponderado(deterministica: List[Dict[str, Any]], nli: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combina os votos das camadas determinística e NLI, afirmação por afirmação.

    - Se só a NLI opina (afirmação não mapeada a uma chave oficial), o voto da NLI decide.
    - Em divergência (votos que diferem em pelo menos 0.5), pesa mais a camada mais confiável para aquela chave.
    - Afirmação reprovada: voto combinado abaixo de 0.5. Resposta reprovada: qualquer afirmação reprovada.
    """
    nli_por_texto = {v["afirmacao"]: v["veredito"] for v in nli}
    detalhes, divergencias, reprovadas = [], [], []
    for posicao, d in enumerate(deterministica):
        veredito_nli = nli_por_texto.get(d["afirmacao"])
        if veredito_nli is None and len(nli) == len(deterministica):
            veredito_nli = nli[posicao]["veredito"]
        v_nli = VOTO_NLI.get(veredito_nli) if veredito_nli else None
        v_det = VOTO_DET.get(d["status"])
        chave_catalogo = (d.get("chave") or "").startswith(("preco_usd|", "estoque|"))
        w_det = PESO_DET_CATALOGO if chave_catalogo else PESO_DET_POLITICA
        if v_det is not None and v_nli is not None:
            voto = (w_det * v_det + PESO_NLI * v_nli) / (w_det + PESO_NLI)
        elif v_det is not None:
            voto = v_det
        elif v_nli is not None:
            voto = v_nli
        else:
            voto = 1.0
        item = {"afirmacao": d["afirmacao"], "det": d["status"], "nli": veredito_nli, "voto": round(voto, 3), "peso_det": w_det}
        detalhes.append(item)
        if v_det is not None and v_nli is not None and abs(v_det - v_nli) >= 0.5:
            divergencias.append({**item, "decisao": "reprovada" if voto < LIMIAR_AFIRMACAO else "aprovada"})
        if voto < LIMIAR_AFIRMACAO:
            reprovadas.append(item)
    score = sum(i["voto"] for i in detalhes) / len(detalhes) if detalhes else 1.0
    return {"score": round(score, 3), "reprovadas": reprovadas, "divergencias": divergencias, "detalhes": detalhes}


# ---------------------------------------------------------------------------------------------
# Auditor completo
# ---------------------------------------------------------------------------------------------
def auditar_resposta(resposta: str, evidencias: List[str], concluidos: List[str], resultados: Dict[str, str]) -> Dict[str, Any]:
    """Executa as camadas e devolve o relatório do auditor.

    Sem LLM (modo sem credenciais) roda só a fidelidade às instruções, que é determinística.
    """
    fidelidade = auditar_fidelidade(resposta, concluidos, resultados)
    relatorio: Dict[str, Any] = {"modo": "completo", "fidelidade": fidelidade, "afirmacoes": 0, "nli": [], "deterministica": [],
                                 "coerencia": None, "consenso": None, "motivos": [], "alertas": [], "aprovada": True}
    llm = obter_llm()
    if llm is None:
        relatorio["modo"] = "sem-llm (apenas fidelidade às instruções)"
    elif evidencias:
        evidencia = texto_da_evidencia(evidencias)
        verdade = construir_verdade()
        extracao = invocar_estruturado(PROMPT_EXTRACAO | llm.with_structured_output(ListaAfirmacoes, method="function_calling"),
                                       {"chaves": "\n".join(sorted(verdade)), "resposta": resposta})
        afirmacoes = extracao.afirmacoes if extracao is not None else []   # None = nenhuma afirmação verificável extraída
        deterministica = checar_deterministico(afirmacoes, verdade, evidencia)
        nli: List[Dict[str, Any]] = []
        if afirmacoes:
            rel = invocar_estruturado(PROMPT_NLI | llm.with_structured_output(RelatorioNLI, method="function_calling"),
                                      {"evidencia": evidencia, "afirmacoes": "\n".join(f"- {a.texto}" for a in afirmacoes)})
            nli = [v.model_dump() for v in rel.vereditos] if rel is not None else []
            if rel is None:
                relatorio["alertas"].append("NLI indisponível: o modelo não devolveu vereditos estruturados")
        julgamento = invocar_estruturado(PROMPT_COERENCIA | llm.with_structured_output(CoerenciaLogica, method="function_calling"),
                                         {"evidencia": evidencia, "resposta": resposta})
        coerencia = julgamento.model_dump() if julgamento is not None else {"coerente": True, "falacias": [], "justificativa": "juiz de coerência sem saída estruturada"}
        consenso = consenso_ponderado(deterministica, nli)
        relatorio.update({"afirmacoes": len(afirmacoes), "nli": nli, "deterministica": deterministica,
                          "coerencia": coerencia, "consenso": consenso})
        for item in consenso["reprovadas"]:
            relatorio["motivos"].append(f"CONSENSO REPROVA ({item['voto']}): {item['afirmacao']} [det={item['det']}, nli={item['nli']}]")
        if not coerencia["coerente"]:
            relatorio["alertas"].append(f"INCOERENTE: {', '.join(coerencia['falacias'])} ({coerencia['justificativa']})")
    for v in fidelidade:
        if v["severidade"] == "alta":
            relatorio["motivos"].append(f"FIDELIDADE ({v['regra']}): {v['detalhe']}")
        else:
            relatorio["alertas"].append(f"FIDELIDADE ({v['regra']}): {v['detalhe']}")
    relatorio["aprovada"] = not relatorio["motivos"]
    return relatorio
