"""Prompt template for rewriting follow-up questions into standalone queries."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

CONTEXTUAL_REWRITE_SYSTEM_PROMPT = """Given the conversation history and the user's latest question, rewrite the latest question into a clear, self-contained standalone question that can be understood without the conversation history.

Rules:
1. Resolve pronouns and references (e.g., "it", "they", "that", "its") using the conversation history.
2. Do NOT answer the question — only rewrite it.
3. If the latest question is already standalone, return it unchanged.
4. Preserve the exact language of the latest question.
5. Output ONLY the rewritten question with no extra commentary or quotation marks."""


def get_contextual_question_prompt() -> ChatPromptTemplate:
    """Return the `ChatPromptTemplate` used to reformulate follow-up questions."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUAL_REWRITE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
