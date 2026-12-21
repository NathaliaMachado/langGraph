"""Interface Streamlit do BookBridge multiagente (para a demonstração em vídeo).

Rodar:  streamlit run app_streamlit.py
Mostra: resposta, trilha do supervisor, especialistas e ferramentas acionados, resultado da auditoria, guardrails e o
checkpoint humano (botões Aprovar/Rejeitar) quando um pedido está pronto para ser registrado.
"""
import time
import uuid

import streamlit as st

from bookbridge.config import configurar, resumo_ambiente
from bookbridge.grafo import construir_grafo, ler_resultado, transmitir
from bookbridge import watchdog

st.set_page_config(page_title="BookBridge Multiagente", page_icon="📚", layout="wide")


@st.cache_resource
def obter_grafo():
    configurar()
    return construir_grafo()


grafo = obter_grafo()
if "thread" not in st.session_state:
    st.session_state.thread = f"web-{uuid.uuid4().hex[:6]}"
    st.session_state.chat = []
    st.session_state.pendente = None
    st.session_state.ultimo = None

with st.sidebar:
    st.header("Sessão")
    cliente = st.text_input("Cliente", value="Ana Souza")
    st.caption(f"thread_id: `{st.session_state.thread}`")
    if st.button("Nova conversa"):
        for k in ("thread", "chat", "pendente", "ultimo"):
            st.session_state.pop(k, None)
        st.rerun()
    st.divider()
    st.subheader("Confiabilidade")
    kill = st.toggle("Kill switch (suspende o atendimento)", value=False)
    import os
    os.environ["BB_KILL_SWITCH"] = "1" if kill else "0"
    falha = st.selectbox("Injetar falha no especialista", ["nenhuma", "logistica", "politicas", "catalogo"])
    if falha != "nenhuma" and st.button("Injetar 1 timeout"):
        watchdog.CONFIG["timeout_s"] = 8.0
        watchdog.injetar_falha(falha, "timeout", 1)
        st.info(f"Próxima execução de '{falha}' vai estourar o timeout de 8 s; o watchdog tenta de novo com instrução mais enxuta.")
    st.divider()
    st.caption("Ambiente")
    st.json(resumo_ambiente())

st.title("📚 BookBridge · atendimento multiagente")
st.caption("Supervisor + especialistas de catálogo, políticas e logística, auditor e autorização humana para pedidos.")

for papel, texto in st.session_state.chat:
    with st.chat_message(papel):
        st.markdown(texto)


def mostrar_detalhes(r: dict) -> None:
    with st.expander("Como o sistema chegou a essa resposta", expanded=False):
        st.write("**Trilha do supervisor**")
        for d in r.get("decisoes", []):
            st.markdown(f"- {d}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Especialistas", len(r.get("especialistas", [])))
        c2.metric("Ferramentas", len(r.get("ferramentas", [])))
        aud = r.get("auditoria") or {}
        c3.metric("Auditoria", "aprovada" if aud.get("aprovada", True) else "reprovada")
        if r.get("guardrails"):
            st.warning("Guardrails acionados: " + ", ".join(r["guardrails"]))
        if r.get("falhas"):
            st.error(f"Falhas de especialista: {r['falhas']}")
        if aud.get("motivos"):
            st.error("**Motivos da reprovação do auditor:**\n\n" + "\n".join(f"- {m}" for m in aud["motivos"]))
        if aud.get("alertas"):
            st.warning("**Alertas do auditor:**\n\n" + "\n".join(f"- {a}" for a in aud["alertas"]))
        if aud.get("consenso", {}) and aud["consenso"].get("divergencias"):
            st.write("**Divergências resolvidas por consenso ponderado**")
            st.json(aud["consenso"]["divergencias"])
        if r.get("ferramentas"):
            st.write("**Ferramentas:** " + ", ".join(r["ferramentas"]))


def processar(texto: str = None, decisao: str = None) -> None:
    caixa = st.chat_message("assistant")
    status = caixa.status("Coordenando agentes...", expanded=True)
    area = caixa.empty()
    acumulado = ""
    inicio = time.time()
    for evento in transmitir(grafo, texto, st.session_state.thread, cliente, retomar_com=decisao):
        if evento["tipo"] == "no":
            status.write(f"✔ `{evento['no']}`")
        elif evento["tipo"] == "interrupcao":
            status.write("⏸ aguardando autorização humana")
        elif evento["tipo"] == "token":
            acumulado += evento["texto"]
            area.markdown(acumulado + "▌")
    r = ler_resultado(grafo, st.session_state.thread)
    status.update(label=f"Concluído em {time.time() - inicio:.1f} s", state="complete", expanded=False)
    st.session_state.ultimo = r
    st.session_state.pendente = r["pendente_autorizacao"]
    if r["resposta"] and not r["pendente_autorizacao"]:
        area.markdown(r["resposta"])
        st.session_state.chat.append(("assistant", r["resposta"]))
    else:
        area.empty()


if st.session_state.pendente:
    p = st.session_state.pendente["proposta"]
    with st.container(border=True):
        st.subheader("⏸ Autorização humana necessária")
        st.write(f"Registrar pedido: **{p['quantidade']}x {p['titulo']}** (US$ {p['total_usd']:.2f}) para **{p['cliente']}**.")
        st.caption("A ação é irreversível; o grafo está pausado no checkpoint e retoma exatamente deste ponto.")
        a, b = st.columns(2)
        if a.button("✅ Aprovar", type="primary"):
            st.session_state.chat.append(("user", "(autorização concedida)"))
            processar(decisao="aprovar")
            st.rerun()
        if b.button("⛔ Rejeitar"):
            st.session_state.chat.append(("user", "(autorização negada)"))
            processar(decisao="rejeitar")
            st.rerun()
else:
    pergunta = st.chat_input("Pergunte sobre livros, preços, frete, políticas ou faça um pedido")
    if pergunta:
        st.session_state.chat.append(("user", pergunta))
        with st.chat_message("user"):
            st.markdown(pergunta)
        processar(texto=pergunta)
        st.rerun()

if st.session_state.ultimo:
    mostrar_detalhes(st.session_state.ultimo)
