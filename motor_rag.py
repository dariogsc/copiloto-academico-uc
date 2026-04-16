"""Motor RAG para reglamentos académicos.

Este módulo:
1) Carga todos los PDFs de la carpeta local `documentos`.
2) Divide el contenido en chunks con `RecursiveCharacterTextSplitter`.
3) Genera embeddings con `GoogleGenerativeAIEmbeddings`.
4) Persiste un vector store local en `chroma_db` usando `Chroma`.
5) Expone `consultar_reglamento(pregunta: str) -> str` para responder consultas.

Está diseñado para ser importado desde una app (por ejemplo, Streamlit).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any, List, Tuple
from urllib.error import URLError
from urllib.request import urlopen


# Rutas base del proyecto
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTOS_DIR = BASE_DIR / "documentos"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "reglamentos_academicos"
GOOGLE_EMBEDDING_CANDIDATOS = [
    "text-embedding-004",
    "models/text-embedding-004",
    "embedding-001",
    "models/embedding-001",
]
GOOGLE_CHAT_MODEL_CANDIDATOS = [
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-pro",
]


def _cargar_dotenv() -> None:
    """Carga variables de entorno desde .env si python-dotenv está instalado."""
    try:
        dotenv_module = importlib.import_module("dotenv")
        dotenv_module.load_dotenv()
    except Exception:
        # Si no está instalado, el sistema puede seguir funcionando con variables
        # ya definidas en el entorno del proceso.
        pass


def _importar_primero(modulos: List[str], atributo: str) -> Any:
    """Importa dinámicamente el primer atributo disponible entre varios módulos."""
    ultimo_error: Exception | None = None
    for modulo in modulos:
        try:
            return getattr(importlib.import_module(modulo), atributo)
        except Exception as exc:
            ultimo_error = exc
    raise ImportError(
        f"No se pudo importar {atributo}. Intentados: {', '.join(modulos)}"
    ) from ultimo_error


# Cargar variables de entorno (ej. GOOGLE_API_KEY) desde .env
_cargar_dotenv()


def _validar_api_key() -> None:
    """Valida que exista la API key de Google en variables de entorno."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "No se encontró GOOGLE_API_KEY. Configúrala en tu entorno o en un archivo .env"
        )


def _listar_pdfs() -> List[Path]:
    """Retorna la lista de PDFs dentro de la carpeta `documentos`."""
    if not DOCUMENTOS_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {DOCUMENTOS_DIR}")

    pdfs = sorted(DOCUMENTOS_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No se encontraron archivos PDF en la carpeta: {DOCUMENTOS_DIR}"
        )
    return pdfs


def _cargar_documentos() -> List[Any]:
    """Carga todos los PDFs de la carpeta `documentos` con `PyPDFLoader`."""
    PyPDFLoader = _importar_primero(
        ["langchain_community.document_loaders", "langchain.document_loaders"],
        "PyPDFLoader",
    )

    documentos: List[Any] = []
    for pdf_path in _listar_pdfs():
        loader = PyPDFLoader(str(pdf_path))
        documentos.extend(loader.load())
    return documentos


def _dividir_documentos(documentos: List[Any]) -> List[Any]:
    """Divide documentos usando chunks de 1000 y overlap de 150."""
    RecursiveCharacterTextSplitter = _importar_primero(
        ["langchain_text_splitters", "langchain.text_splitter"],
        "RecursiveCharacterTextSplitter",
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(documentos)


def _huella_documentos(pdfs: List[Path], embedding_id: str) -> str:
    """Genera una huella simple para detectar cambios en los PDFs fuente."""
    hasher = hashlib.sha256()
    hasher.update(embedding_id.encode("utf-8"))
    for pdf in pdfs:
        stat = pdf.stat()
        hasher.update(str(pdf.name).encode("utf-8"))
        hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
        hasher.update(str(stat.st_size).encode("utf-8"))
    return hasher.hexdigest()


def _crear_embeddings() -> Tuple[Any, str]:
    """Crea embeddings con Gemini y fallback local si la API no soporta embedContent."""
    GoogleGenerativeAIEmbeddings = _importar_primero(
        ["langchain_google_genai"], "GoogleGenerativeAIEmbeddings"
    )

    errores_google: List[str] = []
    for modelo in GOOGLE_EMBEDDING_CANDIDATOS:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model=modelo)
            # Prueba mínima para validar disponibilidad real del endpoint/modelo.
            embeddings.embed_query("prueba")
            return embeddings, f"google:{modelo}"
        except Exception as exc:
            errores_google.append(f"{modelo}: {exc}")

    # Fallback local (sin consumo de API de embeddings de Google).
    HuggingFaceEmbeddings = _importar_primero(
        ["langchain_huggingface", "langchain_community.embeddings"],
        "HuggingFaceEmbeddings",
    )
    modelo_local = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embeddings_local = HuggingFaceEmbeddings(model_name=modelo_local)
    return embeddings_local, f"local:{modelo_local}"


def _crear_llm_google() -> Tuple[Any, str]:
    """Crea LLM de Gemini probando modelos compatibles con el proyecto actual."""
    ChatGoogleGenerativeAI = _importar_primero(
        ["langchain_google_genai"], "ChatGoogleGenerativeAI"
    )

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    def _normalizar_modelo(nombre: str) -> str:
        return nombre[len("models/") :] if nombre.startswith("models/") else nombre

    def _listar_modelos_generate_content() -> List[str]:
        if not api_key:
            return []
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        try:
            with urlopen(url, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []

        disponibles: List[str] = []
        for modelo in data.get("models", []):
            metodos = modelo.get("supportedGenerationMethods", [])
            if "generateContent" in metodos:
                nombre = str(modelo.get("name", "")).strip()
                if nombre:
                    disponibles.append(_normalizar_modelo(nombre))
        return disponibles

    candidatos_env = [os.getenv("GOOGLE_CHAT_MODEL", "").strip()]
    candidatos_descubiertos = _listar_modelos_generate_content()

    candidatos_ordenados: List[str] = []
    for nombre in candidatos_env + GOOGLE_CHAT_MODEL_CANDIDATOS + candidatos_descubiertos:
        nombre = _normalizar_modelo(nombre.strip()) if nombre else ""
        if nombre and nombre not in candidatos_ordenados:
            candidatos_ordenados.append(nombre)

    ultimo_error: Exception | None = None
    for modelo in candidatos_ordenados:
        try:
            llm = ChatGoogleGenerativeAI(model=modelo, temperature=0)
            # Validación mínima del modelo en el endpoint actual.
            llm.invoke("Responde solo OK")
            return llm, modelo
        except Exception as exc:
            ultimo_error = exc

    raise RuntimeError(
        "No se encontró un modelo de chat Gemini compatible. "
        f"Modelos intentados: {', '.join(candidatos_ordenados)}"
    ) from ultimo_error


def _normalizar_respuesta(valor: Any) -> str:
    """Convierte respuestas estructuradas del modelo a texto legible."""
    if valor is None:
        return ""

    if isinstance(valor, str):
        return valor.strip()

    if isinstance(valor, list):
        partes = [_normalizar_respuesta(item) for item in valor]
        texto = "\n".join(p for p in partes if p).strip()
        return texto

    if isinstance(valor, dict):
        # Formato típico: [{"type":"text", "text":"...", "extras":{...}}]
        if "text" in valor:
            return _normalizar_respuesta(valor.get("text"))

        for clave in ("answer", "result", "output_text", "content"):
            if clave in valor:
                return _normalizar_respuesta(valor.get(clave))

        # Último recurso: concatenar valores que sean texto.
        partes = []
        for v in valor.values():
            t = _normalizar_respuesta(v)
            if t:
                partes.append(t)
        return "\n".join(partes).strip()

    return str(valor).strip()


def _persistir_huella(fingerprint: str) -> None:
    """Guarda la huella de los documentos indexados."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    (CHROMA_DIR / ".fingerprint").write_text(fingerprint, encoding="utf-8")


def _leer_huella() -> str | None:
    """Lee la huella persistida, si existe."""
    fingerprint_file = CHROMA_DIR / ".fingerprint"
    if not fingerprint_file.exists():
        return None
    return fingerprint_file.read_text(encoding="utf-8").strip()


def _crear_vector_store() -> Any:
    """Crea o abre el vector store persistente en `chroma_db`."""
    _validar_api_key()

    Chroma = _importar_primero(
        ["langchain_chroma", "langchain_community.vectorstores", "langchain.vectorstores"],
        "Chroma",
    )

    embeddings, embedding_id = _crear_embeddings()
    pdfs = _listar_pdfs()
    fingerprint_actual = _huella_documentos(pdfs, embedding_id)
    fingerprint_guardada = _leer_huella()

    # Si no hay DB o cambió el contenido de origen, reindexamos.
    if not CHROMA_DIR.exists() or fingerprint_actual != fingerprint_guardada:
        documentos = _cargar_documentos()
        chunks = _dividir_documentos(documentos)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
        )
        _persistir_huella(fingerprint_actual)
        return vectorstore

    # Reutiliza la base local ya persistida.
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


class _CadenaRAGSimple:
    """Fallback de cadena RAG compatible con múltiples versiones de LangChain."""

    def __init__(self, retriever: Any, llm: Any, prompt: Any) -> None:
        self._retriever = retriever
        self._llm = llm
        self._prompt = prompt

    def _buscar_documentos(self, pregunta: str) -> List[Any]:
        if hasattr(self._retriever, "invoke"):
            return self._retriever.invoke(pregunta)
        if hasattr(self._retriever, "get_relevant_documents"):
            return self._retriever.get_relevant_documents(pregunta)
        return []

    def invoke(self, payload: dict[str, Any]) -> dict[str, str]:
        pregunta = str(payload.get("input") or payload.get("query") or "").strip()
        documentos = self._buscar_documentos(pregunta)
        contexto = "\n\n".join(
            getattr(doc, "page_content", str(doc)) for doc in documentos
        )

        mensajes = self._prompt.format_messages(context=contexto, input=pregunta)
        respuesta = self._llm.invoke(mensajes)
        contenido = getattr(respuesta, "content", respuesta)
        return {"answer": contenido}


def _crear_cadena_rag():
    """Construye la cadena de recuperación y generación (RAG)."""
    ChatPromptTemplate = _importar_primero(
        ["langchain_core.prompts"], "ChatPromptTemplate"
    )

    # Compatibilidad entre versiones de LangChain:
    # - Nuevas: create_retrieval_chain + create_stuff_documents_chain
    # - Antiguas: RetrievalQA
    create_retrieval_chain = None
    try:
        create_retrieval_chain = _importar_primero(
            ["langchain.chains", "langchain.chains.retrieval"],
            "create_retrieval_chain",
        )
    except Exception:
        create_retrieval_chain = None

    vectorstore = _crear_vector_store()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm, _modelo_chat = _crear_llm_google()

    system_prompt = (
        "Eres un asistente oficial de la universidad. Responde la pregunta del usuario "
        "utilizando ÚNICAMENTE el contexto recuperado de los documentos. "
        "Si la respuesta no está en el contexto, di explícitamente 'No tengo información "
        "oficial sobre esto'. Nunca inventes respuestas."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "Contexto recuperado:\n{context}\n\nPregunta del usuario:\n{input}",
            ),
        ]
    )

    if create_retrieval_chain is not None:
        try:
            create_stuff_documents_chain = _importar_primero(
                ["langchain.chains.combine_documents"], "create_stuff_documents_chain"
            )
            qa_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
            return create_retrieval_chain(
                retriever=retriever,
                combine_docs_chain=qa_chain,
            )
        except Exception:
            pass

    # Fallback universal: evita depender de RetrievalQA en versiones donde no existe.
    return _CadenaRAGSimple(retriever=retriever, llm=llm, prompt=prompt)


# Inicialización perezosa para reutilizar recursos entre consultas.
_RAG_CHAIN = None


def consultar_reglamento(pregunta: str) -> str:
    """Responde una pregunta sobre reglamentos académicos.

    Args:
        pregunta: Consulta en lenguaje natural del usuario.

    Returns:
        Texto de respuesta generado por el modelo.
    """
    global _RAG_CHAIN

    if not pregunta or not pregunta.strip():
        return "Por favor, formula una pregunta válida."

    if _RAG_CHAIN is None:
        _RAG_CHAIN = _crear_cadena_rag()

    pregunta_limpia = pregunta.strip()
    resultado = _RAG_CHAIN.invoke({"input": pregunta_limpia, "query": pregunta_limpia})

    if isinstance(resultado, dict):
        respuesta = resultado.get("answer") or resultado.get("result")
        texto = _normalizar_respuesta(respuesta)
        return texto or "No tengo información oficial sobre esto"

    texto = _normalizar_respuesta(resultado)
    return texto or "No tengo información oficial sobre esto"


if __name__ == "__main__":
    # Bloque opcional para prueba manual rápida por consola.
    consulta = input("Escribe tu pregunta sobre reglamentos académicos: ").strip()
    print(consultar_reglamento(consulta))

