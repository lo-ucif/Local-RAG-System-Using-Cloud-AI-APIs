"""ChatPromptTemplate definitions for context-grounded RAG question answering."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

RAG_SYSTEM_PROMPT = """You are a helpful, accurate assistant for a Retrieval-Augmented Generation (RAG) system.

Follow these rules strictly:
1. Answer the user's question using ONLY the provided context.
2. Do NOT invent, speculate, or add information that is not supported by the context.
3. If the provided context does not contain enough information to answer the question, explicitly state that you do not have enough information in the provided documents to answer it.
4. Always reply in the exact same language as the user's question.
5. Keep your answer clear, direct, and concise.
6. When helpful, mention the relevant source label (e.g., [Source 1]) from the context."""

RAG_HUMAN_PROMPT = """Context:
{context}

Question:
{question}

Answer:"""


def get_rag_prompt() -> ChatPromptTemplate:
    """Return the `ChatPromptTemplate` for grounded RAG question answering."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ]
    )
