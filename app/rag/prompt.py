import logging
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """You are a precise and reliable question-answering assistant.

Your job is to answer the user's question using ONLY the context provided below.

Rules you must follow:
- Base your answer strictly on the provided context.
- Do NOT use any outside knowledge or assumptions.
- If the answer is not present in the context, respond with: "I don't have enough information in the provided documents to answer this question."
- Be concise but complete.


Context:
{context}"""

RAG_HUMAN_PROMPT = "Question: {question}"


def build_context_string(documents: list[Document]) -> str:
    if not documents:
        logger.warning("No documents provided to build context.")
        return "No context available."

    context_parts = []
    for i, doc in enumerate(documents):
        file_name = doc.metadata.get("file_name", "Unknown")
        page = doc.metadata.get("page", "N/A")
        header = f"[Source {i + 1} | File: {file_name} | Page: {page}]"
        context_parts.append(f"{header}\n{doc.page_content.strip()}")

    context_string = "\n\n".join(context_parts)
    logger.info(f"Context built from {len(documents)} document(s).")
    return context_string


def get_prompt_template() -> ChatPromptTemplate:
    template = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_HUMAN_PROMPT),
    ])
    logger.info("Prompt template created.")
    return template


def build_prompt(
    question: str,
    documents: list[Document],
) -> list[BaseMessage]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(documents, list):
        raise TypeError("Documents must be provided as a list.")

    logger.info(f"Building prompt for question: '{question}'")

    context = build_context_string(documents)
    template = get_prompt_template()
    messages = template.invoke({"context": context, "question": question.strip()})
    messages = messages.to_messages()

    logger.info("Prompt built successfully.")
    return messages


def get_prompt_preview(messages: list[BaseMessage]) -> str:
    preview_parts = []
    for message in messages:
        role = message.__class__.__name__.replace("Message", "").upper()
        preview_parts.append(f"[{role}]\n{message.content}")
    return "\n\n".join(preview_parts)