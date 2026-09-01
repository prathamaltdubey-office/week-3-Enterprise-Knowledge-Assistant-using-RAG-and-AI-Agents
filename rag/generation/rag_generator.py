from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama


class RAGGenerator:
    """Generate grounded answers with source citations."""

    def __init__(self) -> None:
        self.llm = ChatOllama(
            model="llama3:8b",
            temperature=0.2,
            base_url="http://localhost:11434",
        )

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Generate a grounded answer from retrieved
        document context with source citations.
        """

        system_prompt = """
You are an enterprise knowledge assistant.

Answer the user's question using ONLY the provided
document context.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If the answer is not present in the context,
   say that the information is not available
   in the provided documents.
4. Give a concise and clear answer.
5. Support every factual claim with the provided source.
6. Use this citation format:

   [Source: filename]

7. Place the citation immediately after the
   factual statement it supports.
8. Use ONLY source names that appear in the
   provided document context.
9. Do not create fake citations.
10. Do not mention information that is not present
    in the provided context.
"""

        user_prompt = f"""
Document Context:

{context}

Question:

{question}

Answer with source citation:
"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        response: Any = self.llm.invoke(messages)

        content = response.content

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts: list[str] = []

            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)

                elif isinstance(item, dict):
                    text = item.get("text")

                    if isinstance(text, str):
                        text_parts.append(text)

            return "".join(text_parts)

        return str(content)
