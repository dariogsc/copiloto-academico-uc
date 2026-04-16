"""Interfaz Streamlit para el chatbot RAG de reglamentos académicos."""

from __future__ import annotations

import streamlit as st

from motor_rag import consultar_reglamento


st.set_page_config(page_title="Copiloto Académico UC", page_icon="🎓", layout="centered")

st.title("🎓 Copiloto Académico UC")
st.caption("Consultas sobre reglamentos académicos con RAG")


# Historial de chat en sesión
if "messages" not in st.session_state:
	st.session_state.messages = [
		{
			"role": "assistant",
			"content": "Hola. Soy el asistente oficial de reglamentos. ¿Qué te gustaría consultar?",
		}
	]


# Renderizar historial
for msg in st.session_state.messages:
	with st.chat_message(msg["role"]):
		st.write(msg["content"])


# Entrada de usuario
pregunta = st.chat_input("Escribe tu pregunta sobre reglamentos académicos")

if pregunta:
	st.session_state.messages.append({"role": "user", "content": pregunta})
	with st.chat_message("user"):
		st.write(pregunta)

	with st.chat_message("assistant"):
		with st.spinner("Consultando reglamentos oficiales..."):
			try:
				respuesta = consultar_reglamento(pregunta)
			except Exception as exc:
				respuesta = (
					"Ocurrió un error al procesar tu consulta. "
					"Verifica la configuración de GOOGLE_API_KEY y la carpeta documentos.\n\n"
					f"Detalle técnico: {exc}"
				)
		st.write(respuesta)

	st.session_state.messages.append({"role": "assistant", "content": respuesta})


with st.sidebar:
	st.subheader("Estado del sistema")
	st.markdown("- Fuente documental: carpeta `documentos`")
	st.markdown("- Base vectorial local: `chroma_db`")
	st.markdown("- Modelo: `gemini-1.5-flash`")
