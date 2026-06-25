from openai import APIConnectionError, AuthenticationError, OpenAIError, RateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from api.rag_backend.config import settings
from api.rag_backend.embeddings import embed_texts
from api.rag_backend.models import Source
from api.rag_backend.vector_store import query_chunks


SYSTEM_PROMPT = """You are a company knowledge assistant.
Answer the user's question using only the provided document context.
If the context does not contain the answer, say you do not know from the uploaded documents.
Keep the answer concise and cite the source names naturally when useful.

Document context:
{context}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def answer_question(question: str) -> tuple[str, list[Source]]:
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question is required.")

    question_embedding = embed_texts([cleaned_question])[0]
    matches = query_chunks(question_embedding)

    if not matches:
        return "I do not have any indexed document context yet. Upload a document first.", []

    context = _build_context(matches)
    answer = _generate_answer(cleaned_question, context)
    sources = [
        Source(
            file_name=match["file_name"],
            page=match["page"],
            text_preview=_preview(match["text"]),
        )
        for match in matches
    ]
    return answer, sources


def _generate_answer(question: str, context: str) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OpenAI API key is not configured.")

    try:
        model = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
        )
        chain = ANSWER_PROMPT | model | StrOutputParser()
        return chain.invoke({"context": context, "question": question}) or "I could not generate an answer."
    except AuthenticationError as exc:
        raise RuntimeError("OpenAI rejected the API key. Check OPENAI_API_KEY in Vercel.") from exc
    except RateLimitError as exc:
        raise RuntimeError("OpenAI rate limit reached. Please try again later.") from exc
    except APIConnectionError as exc:
        raise RuntimeError("Could not connect to OpenAI. Check internet, firewall, VPN, or proxy settings.") from exc
    except OpenAIError as exc:
        raise RuntimeError("Answer generation failed.") from exc


def _build_context(matches: list[dict]) -> str:
    blocks = []
    for index, match in enumerate(matches, start=1):
        page_text = f", page {match['page']}" if match["page"] else ""
        blocks.append(f"[Source {index}: {match['file_name']}{page_text}]\n{match['text']}")
    return "\n\n".join(blocks)


def _preview(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."
