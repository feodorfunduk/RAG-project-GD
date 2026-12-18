from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

INDEX_PATH = Path("index.json")
TOP_K = 3 # кол-во лучших фрагментов
TEMPERATURE = 0.2 # стабильные ответы
REASONING_EFFORT = "low"
MAX_OUTPUT_TOKENS = 2000

INSTRUCTIONS = (
    "Ты — помощник по учебным материалам и документации. "
    "Если в запросе переданы «Фрагменты из базы знаний», ЗАПРЕЩЕНО использовать "
    "собственные знания или домысливать факты, которых нет в этих фрагментах: "
    "отвечай исключительно по переданному тексту, обосновывая утверждения "
    "ссылкой вида [F01]. Если ответа в фрагментах нет, прямо сообщи об этом "
    "и перечисли, каких именно сведений не хватает. "
    "Если фрагменты не переданы и задан только вопрос, ответь на него по своим знаниям."
)


def get_env_config() -> dict[str, str]:
    load_dotenv()
    api_key = os.getenv("API_KEY") or os.getenv("LLM_API_KEY") or "None"
    llm_base_url = os.getenv("LLM_BASE_URL", "")
    llm_model = os.getenv("LLM_MODEL", "")
    emb_base_url = os.getenv("EMB_BASE_URL") or os.getenv("EMBEDDING_BASE_URL") or llm_base_url
    emb_model = os.getenv("EMB_MODEL") or os.getenv("EMBEDDING_MODEL") or ""

    if not llm_base_url or not emb_base_url or not emb_model or not llm_model:
        raise ValueError(
            "В .env должны быть заданы LLM_BASE_URL, LLM_MODEL, EMB_MODEL, EMB_BASE_URL"
        )

    return {
        "api_key": api_key,
        "llm_base_url": llm_base_url,
        "emb_base_url": emb_base_url,
        "emb_model": emb_model,
        "llm_model": llm_model
    }


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def call_llm(client: OpenAI, model: str, instructions: str, user_input: str, temperature: float = TEMPERATURE) -> str:
    """Вызывает Responses API со слабым размышлением (при отказе — без reasoning)."""
    try:
        resp = client.responses.create(
            model=model,
            instructions=instructions,
            input=user_input,
            temperature=temperature,
            reasoning={"effort": REASONING_EFFORT},
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
    except BadRequestError:
        resp = client.responses.create(
            model=model,
            instructions=instructions,
            input=user_input,
            temperature=temperature,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
    return resp.output_text or ""


def main() -> None:
    cfg = get_env_config()
    emb_client = OpenAI(base_url=cfg["emb_base_url"], api_key=cfg["api_key"])
    llm_client = OpenAI(base_url=cfg["llm_base_url"], api_key=cfg["api_key"])

    with INDEX_PATH.open("r", encoding="utf-8") as f:
        records = json.load(f)

    question = input("Введите вопрос: ").strip()
    if not question:
        print("Пустой вопрос")
        return

    emb_response = emb_client.embeddings.create(
        model=cfg["emb_model"],
        input=question,
    )
    query_vec = np.asarray(emb_response.data[0].embedding, dtype=np.float32)

    scored: list[tuple[float, dict]] = []
    for record in records:
        doc_vec = np.asarray(record["embedding"], dtype=np.float32)
        score = cosine_similarity(query_vec, doc_vec)
        scored.append((score, record))

    # Отбор по полным значениям сходства
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_fragments = scored[:TOP_K]

    print("\n=== Найденные фрагменты (топ-3) ===")
    for score, fragment in top_fragments:
        print(f"ID: {fragment['id']} | Оценка: {score:.3f}")
        print(f"Источник: {fragment['source']}")
        print(f"Текст: {fragment['text']}\n")

    labelled_fragments = [
        f"[{fragment['id']}] {fragment['text']}" for _, fragment in top_fragments
    ]
    rag_prompt = (
        "Фрагменты из базы знаний:\n"
        + "\n\n".join(labelled_fragments)
        + f"\n\nВопрос: {question}"
    )

    print("=== Текст запроса к модели (С RAG) ===")
    print(rag_prompt)
    print("=" * 40)

    answer_with_rag = call_llm(llm_client, cfg["llm_model"], INSTRUCTIONS, rag_prompt)
    answer_without_rag = call_llm(llm_client, cfg["llm_model"], INSTRUCTIONS, question)

    print("\n=== С RAG ===")
    print(answer_with_rag)

    print("\n=== Без RAG ===")
    print(answer_without_rag)


if __name__ == "__main__":
    main()
