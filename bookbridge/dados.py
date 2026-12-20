"""Dados do domínio BookBridge: catálogo, pedidos e políticas (mesma base do projeto LangChain)."""
import os
import sqlite3
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_PATH = os.environ.get("BB_DB_PATH", "bookbridge.db")

LIVROS = [
    (1, "Effective Java", "Joshua Bloch", "Programação", 54.00, 12, "Inglês"),
    (2, "Designing Data-Intensive Applications", "Martin Kleppmann", "Engenharia de Dados", 62.00, 9, "Inglês"),
    (3, "AI Engineering", "Chip Huyen", "Inteligência Artificial", 69.00, 15, "Inglês"),
    (4, "Designing Machine Learning Systems", "Chip Huyen", "Inteligência Artificial", 59.00, 7, "Inglês"),
    (5, "Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow", "Aurélien Géron", "Inteligência Artificial", 78.00, 0, "Inglês"),
    (6, "Deep Learning", "Ian Goodfellow, Yoshua Bengio e Aaron Courville", "Inteligência Artificial", 89.00, 5, "Inglês"),
    (7, "Build a Large Language Model (From Scratch)", "Sebastian Raschka", "Inteligência Artificial", 49.00, 20, "Inglês"),
    (8, "Clean Code", "Robert C. Martin", "Programação", 42.00, 18, "Inglês"),
    (9, "Pattern Recognition and Machine Learning", "Christopher Bishop", "Inteligência Artificial", 95.00, 3, "Inglês"),
    (10, "Speech and Language Processing", "Dan Jurafsky e James H. Martin", "Inteligência Artificial", 84.00, 6, "Inglês"),
]

PEDIDOS = [
    (1001, "Ana Souza", 3, 1, "entregue", "2026-09-02"),
    (1002, "Bruno Lima", 1, 2, "em transporte", "2026-10-28"),
    (1003, "Carla Dias", 7, 1, "processando", "2026-11-04"),
    (1004, "Ana Souza", 8, 1, "entregue", "2026-09-02"),
    (1005, "Diego Alves", 6, 1, "cancelado", "2026-10-10"),
]

SCHEMA_SQL = """Tabelas do banco SQLite:
livros(id INTEGER, titulo TEXT, autor TEXT, categoria TEXT, preco_usd REAL, estoque INTEGER, idioma TEXT)
pedidos(id INTEGER, cliente TEXT, livro_id INTEGER, quantidade INTEGER, status TEXT, data_pedido TEXT)
Relação: pedidos.livro_id referencia livros.id.
Valores de status: 'processando', 'em transporte', 'entregue', 'cancelado'."""


def criar_banco() -> None:
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    con.executescript(
        """
        CREATE TABLE livros (
            id INTEGER PRIMARY KEY, titulo TEXT NOT NULL, autor TEXT NOT NULL, categoria TEXT NOT NULL,
            preco_usd REAL NOT NULL, estoque INTEGER NOT NULL, idioma TEXT NOT NULL);
        CREATE TABLE pedidos (
            id INTEGER PRIMARY KEY, cliente TEXT NOT NULL, livro_id INTEGER NOT NULL,
            quantidade INTEGER NOT NULL, status TEXT NOT NULL, data_pedido TEXT NOT NULL,
            FOREIGN KEY (livro_id) REFERENCES livros(id));
        """
    )
    con.executemany("INSERT INTO livros VALUES (?,?,?,?,?,?,?)", LIVROS)
    con.executemany("INSERT INTO pedidos VALUES (?,?,?,?,?,?)", PEDIDOS)
    con.commit()
    con.close()


def conexao_somente_leitura() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


DOCUMENTOS_POLITICAS = [
    {
        "fonte": "BB-FRETE-2026-V2",
        "dominio": "frete e entrega",
        "titulo": "POLÍTICA DE FRETE E ENTREGA (COD: BB-FRETE-2026-V2)",
        "secoes": [
            "1. TARIFAS POR REGIÃO: o frete é calculado pela região da UF de destino. Sudeste: R$ 19,90. Sul e Centro-Oeste: R$ 24,90. Nordeste: R$ 29,90. Norte: R$ 39,90.",
            "2. ISENÇÃO DE FRETE: pedidos com subtotal igual ou superior a R$ 250,00 recebem isenção total do frete, em qualquer região. O subtotal considera apenas o valor dos livros, sem o frete.",
            "3. PRAZOS DE ENTREGA: livros em estoque nacional são entregues em 2 a 5 dias úteis no Sudeste e em 4 a 8 dias úteis nas demais regiões. Livros importados sob encomenda, sem estoque nacional, levam de 10 a 15 dias úteis contados da confirmação do pagamento.",
            "4. RASTREAMENTO: o código de rastreio é enviado por e-mail em até 24 horas após a postagem. Endereço incorreto informado pelo cliente gera novo frete de reenvio por conta do cliente.",
        ],
    },
    {
        "fonte": "BB-TROCAS-2026-V3",
        "dominio": "trocas e devoluções",
        "titulo": "POLÍTICA DE TROCAS, DEVOLUÇÕES E ESTORNOS (COD: BB-TROCAS-2026-V3)",
        "secoes": [
            "1. DIREITO DE ARREPENDIMENTO: o cliente pode desistir da compra no prazo de 7 (sete) dias corridos contados da data de recebimento do pedido, sem necessidade de justificativa, desde que o exemplar esteja lacrado ou sem marcas de uso.",
            "2. LOGÍSTICA REVERSA: para exercer o arrependimento, o cliente abre um chamado informando o número do pedido. A BookBridge emite um código de postagem reversa gratuito, válido por 10 dias corridos.",
            "3. ESTORNO: após o recebimento e a conferência do exemplar devolvido, o estorno integral do valor dos livros é processado em até 5 dias úteis, na mesma forma de pagamento. O frete pago na compra é estornado quando a desistência ocorre dentro do prazo de arrependimento.",
            "4. EXEMPLAR AVARIADO OU DEFEITUOSO: livros que chegarem com dano de transporte, páginas faltantes ou erro de impressão podem ser reenviados ou estornados, à escolha do cliente, em até 30 dias corridos do recebimento, mediante envio de fotos.",
            "5. ITENS NÃO ELEGÍVEIS: livros com lacre violado ou marcas de uso não são elegíveis ao arrependimento, salvo defeito de fabricação comprovado.",
        ],
    },
    {
        "fonte": "BB-PAGAMENTO-2026-V1",
        "dominio": "pagamento e câmbio",
        "titulo": "PAGAMENTO, CÂMBIO E TRIBUTOS DE IMPORTAÇÃO (COD: BB-PAGAMENTO-2026-V1)",
        "secoes": [
            "1. PREÇOS E CÂMBIO: os preços do catálogo são cadastrados em dólares americanos (USD). O valor em reais é calculado pela cotação USD/BRL do momento da compra, acrescida de spread operacional de 2% (dois por cento) sobre a cotação.",
            "2. TRIBUTOS: os tributos de importação já estão incluídos no preço final exibido ao cliente. Não há cobrança de taxas na entrega.",
            "3. FORMAS DE PAGAMENTO: aceitamos Pix, com desconto de 5% sobre o valor dos livros, e cartão de crédito em até 6 parcelas sem juros para compras a partir de R$ 300,00. Não aceitamos boleto bancário.",
            "4. CONFIRMAÇÃO: o pagamento via Pix é confirmado em até 10 minutos e o de cartão em até 2 horas. Pedidos não pagos em 24 horas são cancelados automaticamente.",
        ],
    },
    {
        "fonte": "BB-FIDELIDADE-2026-V1",
        "dominio": "fidelidade e atendimento",
        "titulo": "PROGRAMA DE FIDELIDADE E ATENDIMENTO (COD: BB-FIDELIDADE-2026-V1)",
        "secoes": [
            "1. ACÚMULO: cada R$ 10,00 gastos em livros geram 1 ponto BookPoints. Os pontos expiram em 12 meses.",
            "2. RESGATE: cada 500 pontos equivalem a R$ 25,00 de desconto, limitado a 20% do subtotal do pedido.",
            "3. ATENDIMENTO: o atendimento humano funciona de segunda a sexta, das 9h às 18h, horário de Brasília. O assistente virtual funciona 24 horas por dia, mas não executa estornos nem altera pedidos já enviados.",
            "4. PRIVACIDADE: os dados do cliente são usados apenas para processar pedidos e personalizar recomendações; o cliente pode pedir a exclusão do histórico de preferências a qualquer momento.",
        ],
    },
]

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def preparar_chunks() -> List[Document]:
    divisor_secundario = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks: List[Document] = []
    for doc in DOCUMENTOS_POLITICAS:
        for secao in doc["secoes"]:
            texto = f"{doc['titulo']}\n{secao}"
            pedacos = [texto] if len(texto) <= 700 else divisor_secundario.split_text(texto)
            for pedaco in pedacos:
                chunks.append(Document(page_content=pedaco, metadata={"fonte": doc["fonte"], "dominio": doc["dominio"]}))
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"CHK_{i:02d}"
    return chunks


def garantir_banco() -> None:
    """Cria o banco SQLite se ainda não existir (idempotente, seguro para múltiplos imports)."""
    if not os.path.exists(DB_PATH):
        criar_banco()
