# Copiloto Académico UC (RAG con Streamlit + LangChain + Gemini)

Asistente conversacional para consultas sobre reglamentos académicos, construido con enfoque **RAG** (Retrieval-Augmented Generation).

El sistema:
- Carga PDFs desde la carpeta `documentos/`.
- Divide contenido en chunks.
- Crea/usa una base vectorial local (`chroma_db/`).
- Recupera contexto relevante.
- Genera respuesta con modelos Gemini (selección dinámica de modelo compatible).

---

## Estructura del proyecto

- `app.py`: interfaz web con Streamlit.
- `motor_rag.py`: lógica RAG (ingesta, embeddings, recuperación y generación).
- `documentos/`: PDFs fuente (reglamentos).
- `.env`: variables de entorno (API keys / configuración).
- `requirements.txt`: dependencias.
- `chroma_db/`: índice vectorial local (se crea automáticamente).

---

## Requisitos

- Python 3.10+
- Entorno conda recomendado (ejemplo: `copiloto_env`)
- API key de Google AI Studio (`GOOGLE_API_KEY`)

---

## Instalación

### 1) Activar entorno (conda)

```bash
conda activate copiloto_env
```

### 2) Instalar dependencias

```bash
python -m pip install -U pip
python -m pip install -U -r requirements.txt
```

### 3) Configurar variables de entorno

Crear/editar `.env` en la raíz del proyecto:

```env
GOOGLE_API_KEY=tu_api_key_aqui
# Opcional: fijar un modelo concreto de chat
# GOOGLE_CHAT_MODEL=gemini-3.1-flash-lite-preview
```

---

## Ejecución

```bash
python -m streamlit run app.py
```

Luego abrir la URL local que muestra Streamlit (normalmente `http://localhost:8501`).

---

## Cómo funciona internamente

### `app.py`
- Inicializa la UI (título, chat, sidebar).
- Mantiene historial en `st.session_state`.
- Envía cada pregunta a `consultar_reglamento()`.
- Muestra respuesta o error técnico controlado.

### `motor_rag.py`
1. **Carga y validación**
   - Carga `.env`.
   - Verifica `GOOGLE_API_KEY`.
   - Lista PDFs en `documentos/`.

2. **Ingesta y fragmentación**
   - Usa `PyPDFLoader` para leer PDFs.
   - Divide texto con `RecursiveCharacterTextSplitter`.

3. **Embeddings (con fallback)**
   - Intenta embeddings de Google (`GoogleGenerativeAIEmbeddings`).
   - Si fallan por disponibilidad/API, usa embeddings locales (`sentence-transformers`).

4. **Vector store local**
   - Crea/reusa `Chroma` en `chroma_db/`.
   - Usa huella (`.fingerprint`) para reindexar solo cuando cambian PDFs o modelo de embeddings.

5. **Modelo de chat Gemini**
   - Descubre modelos compatibles vía `ListModels`.
   - Prueba candidatos y selecciona automáticamente uno disponible.
   - Si existe `GOOGLE_CHAT_MODEL`, se prioriza.

6. **Cadena RAG**
   - Recupera `k=4` chunks relevantes.
   - Construye prompt con contexto recuperado.
   - Genera respuesta con restricciones de “solo contexto”.
   - Incluye fallback de cadena para compatibilidad entre versiones de LangChain.

7. **Normalización de salida**
   - Limpia respuestas estructuradas del modelo y entrega texto legible para la UI.

---

## Notas de rendimiento

- La **primera indexación** puede tardar (depende de tamaño/cantidad de PDFs y hardware).
- Consultas posteriores son más rápidas porque reutilizan `chroma_db/`.
- Si cambias PDFs, se reindexa automáticamente.

---

## Solución de problemas

### 1) `No se encontró GOOGLE_API_KEY`
- Verifica `.env` y reinicia Streamlit.

### 2) Errores `NOT_FOUND` de modelo Gemini
- Ocurre cuando el proyecto no tiene ese modelo habilitado en la API/version.
- El motor ya intenta selección dinámica y fallback.
- Opcional: fija `GOOGLE_CHAT_MODEL` en `.env` con uno disponible en tu proyecto.

### 3) Errores de imports en LangChain
- Instala/actualiza dependencias:
  ```bash
  python -m pip install -U -r requirements.txt
  ```

### 4) Error de módulos de visión (`torchvision`) al usar embeddings locales
- Instalar explícitamente:
  ```bash
  python -m pip install torchvision
  ```

---

## Seguridad

- **No compartas** tu `GOOGLE_API_KEY` en capturas, repositorios o chats.
- Si la key se expuso, **rótala** en Google AI Studio.
- Añade `.env` al `.gitignore` si el repo se versiona.

---

## Próximas mejoras sugeridas

- Mostrar en sidebar el modelo realmente seleccionado en runtime.
- Botón “Reindexar ahora”.
- Citación de fuente por página/documento en cada respuesta.
- Evaluación de calidad de recuperación (RAG metrics).
