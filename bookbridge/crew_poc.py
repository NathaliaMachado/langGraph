"""Comparação de frameworks no MESMO componente: o especialista de políticas em LangGraph x CrewAI.

Para não misturar dependências (o `crewai` traz versões próprias de pydantic, openai e litellm), o CrewAI roda em um ambiente virtual
separado, como processo persistente (`crew_worker.py`). A ferramenta de busca é a mesma nos dois lados: o notebook a expõe por HTTP
local (`ServidorFerramenta`), o que também permite OBSERVAR as chamadas de ferramenta do CrewAI (consultas e trechos devolvidos).
"""
import json
import os
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from .agentes import ESPECIALISTAS
from .alternativas import SistemaBase
from .vetor import buscar_politicas_vetor

PASTA_VENV = "/tmp/venv_crewai"
ARQUIVO_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crew_worker.py")
PREFIXO = "@@RESULT@@"


def python_do_venv(pasta: str = PASTA_VENV) -> str:
    return os.path.join(pasta, "Scripts" if os.name == "nt" else "bin", "python")


def _executar(comando: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(comando, capture_output=True, text=True)


def preparar_ambiente(pasta: str = PASTA_VENV) -> str:
    """Cria o venv e instala o crewai nele (uma vez). Devolve o caminho do Python do venv.

    No Colab/Debian o módulo `venv` pode falhar por falta do `ensurepip` (pacote python3-venv). O venv fica criado, porém sem pip;
    nesse caso a instalação é feita com o `uv`, que dispensa o pip do venv.
    """
    python = python_do_venv(pasta)
    if not os.path.exists(python):
        _executar([sys.executable, "-m", "venv", pasta])          # pode terminar com erro de ensurepip, deixando o venv sem pip
    if not os.path.exists(python):                                 # nem o venv foi criado: usa o uv
        _executar([sys.executable, "-m", "pip", "install", "-q", "uv"])
        r = _executar([sys.executable, "-m", "uv", "venv", pasta, "--python", sys.executable])
        if r.returncode != 0:
            raise RuntimeError("Não foi possível criar o ambiente virtual:\n" + r.stderr[-1500:])
    if not disponivel(python):
        if _executar([python, "-m", "pip", "--version"]).returncode == 0:
            r = _executar([python, "-m", "pip", "install", "-q", "crewai"])
        else:
            _executar([sys.executable, "-m", "pip", "install", "-q", "uv"])
            r = _executar([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", python, "crewai"])
        if r.returncode != 0 or not disponivel(python):
            raise RuntimeError("Falha ao instalar o crewai no ambiente separado:\n" + (r.stderr or r.stdout)[-1500:])
    return python


def disponivel(python: str = None) -> bool:
    python = python or python_do_venv()
    if not os.path.exists(python):
        return False
    return subprocess.run([python, "-c", "import crewai"], capture_output=True).returncode == 0


def versao(python: str = None) -> str:
    python = python or python_do_venv()
    r = subprocess.run([python, "-c", "import importlib.metadata as m; print(m.version('crewai'))"], capture_output=True, text=True)
    return r.stdout.strip() or "?"


class ServidorFerramenta:
    """Expõe `buscar_politicas_vetor` em http://127.0.0.1:<porta>/buscar e registra cada chamada."""

    def __init__(self) -> None:
        self.chamadas: List[Dict[str, str]] = []
        servidor = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                consulta = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("consulta", [""])[0]
                try:
                    texto = str(buscar_politicas_vetor(consulta))
                except Exception as erro:
                    texto = f"Erro na busca: {type(erro).__name__}: {erro}"
                servidor.chamadas.append({"consulta": consulta, "saida": texto})
                corpo = texto.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(corpo)))
                self.end_headers()
                self.wfile.write(corpo)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/buscar"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def fechar(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class SistemaCrewPoliticas(SistemaBase):
    """Especialista de políticas em CrewAI (processo persistente no venv), com as mesmas instruções do especialista LangGraph."""
    nome = "crewai_politicas"

    def __init__(self, python: str = None, cliente_id: str = "Ana Souza") -> None:
        super().__init__()
        self.python = python or python_do_venv()
        self.servidor = ServidorFerramenta()
        instrucoes = ESPECIALISTAS["politicas"][0].format(cliente_id=cliente_id)
        self.proc = subprocess.Popen([self.python, ARQUIVO_WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1, cwd="/tmp", env={**os.environ, "OTEL_SDK_DISABLED": "true"})
        self._enviar({"instrucoes": instrucoes, "url_ferramenta": self.servidor.url})
        pronto = self._ler()
        if not pronto.get("pronto"):
            raise RuntimeError(f"Worker do CrewAI não iniciou: {pronto}")

    def _enviar(self, obj: Dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _ler(self) -> Dict[str, Any]:
        while True:
            linha = self.proc.stdout.readline()
            if not linha:
                raise RuntimeError("Worker do CrewAI encerrou sem resposta.")
            if linha.startswith(PREFIXO):
                return json.loads(linha[len(PREFIXO):])

    def responder(self, pergunta: str, thread_id: str = "", cliente_id: str = "cliente") -> Dict[str, Any]:
        self.servidor.chamadas.clear()
        self._enviar({"pergunta": pergunta})
        saida = self._ler()
        if saida.get("erro"):
            raise RuntimeError(saida["erro"])
        chamadas = list(self.servidor.chamadas)
        return {"resposta": saida["resposta"], "especialistas": ["politicas"],
                "ferramentas": ["buscar_politicas"] * len(chamadas),
                "evidencias": [f"[buscar_politicas({json.dumps({'consulta': c['consulta']}, ensure_ascii=False)})]\n{c['saida']}" for c in chamadas],
                "tokens_crew": saida.get("tokens", 0)}

    def fechar(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.terminate()
        finally:
            self.servidor.fechar()


# ---------------------------------------------------------------------------------------------
# Tamanho do código de cada implementação (linhas não vazias e sem comentários)
# ---------------------------------------------------------------------------------------------
def linhas_de_codigo(fonte: str) -> int:
    return sum(1 for l in fonte.splitlines() if l.strip() and not l.strip().startswith("#"))


def fonte_de(arquivo: str, nomes: List[str]) -> str:
    """Trechos (funções ou classes de topo) de um arquivo .py, localizados por nome."""
    import ast
    texto = open(arquivo, encoding="utf-8").read()
    arvore = ast.parse(texto)
    return "\n".join(ast.get_source_segment(texto, no) for no in arvore.body
                     if isinstance(no, (ast.FunctionDef, ast.ClassDef)) and no.name in nomes)


def comparar_tamanho() -> Dict[str, int]:
    pasta = os.path.dirname(os.path.abspath(__file__))
    langgraph = fonte_de(os.path.join(pasta, "agentes.py"), ["construir_subgrafo"]) + "\n" + \
        fonte_de(os.path.join(pasta, "alternativas.py"), ["SistemaPoliticasLangGraph"])
    crewai = fonte_de(ARQUIVO_WORKER, ["construir_agente", "executar"])
    return {"langgraph_politicas": linhas_de_codigo(langgraph), "crewai_politicas": linhas_de_codigo(crewai)}
