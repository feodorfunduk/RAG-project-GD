"""Шаг 3. Построение индекса эмбеддингов из corpus.json в index.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

CORPUS_PATH = Path("corpus.json")
INDEX_PATH = Path("index.json")
BATCH_SIZE = 16


def get_env_config() -> dict[str, str]:
    load_dotenv()
    api_key = os.getenv("API_KEY", "None")
    llm_base_url = os.getenv("LLM_BASE_URL", "")
    emb_base_url = os.getenv("EMB_BASE_URL", "")
    emb_model = os.getenv("EMB_MODEL", "")

    if not emb_base_url or not emb_model:
        raise ValueError(
            "В .env должны быть заданы EMB_BASE_URL и EMB_MODEL"
        )

    return {
        "api_key": api_key,
        "emb_base_url": emb_base_url,
        "emb_model": emb_model
    }


def main() -> None:
    cfg = get_env_config()
    client = OpenAI(base_url=cfg["emb_base_url"], api_key=cfg["api_key"])

    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    records: list[dict] = []
    total = len(corpus)

    for start in range(0, total, BATCH_SIZE):
        batch = corpus[start : start + BATCH_SIZE]
        inputs = [f"{item['text']}" for item in batch]

        response = client.embeddings.create(model=cfg["emb_model"], input=inputs)

        # Связываем каждый вектор с исходной записью по полю item.index из ответа API
        batch_vectors: list[list[float] | None] = [None] * len(batch)
        for item in response.data:
            batch_vectors[item.index] = list(item.embedding)

        for item, vector in zip(batch, batch_vectors):
            if not vector:
                raise RuntimeError(f"Пустой вектор для фрагмента {item['id']}")
            records.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "source": item["source"],
                    "embedding": vector,
                }
            )

    with INDEX_PATH.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    dimensions = {len(record["embedding"]) for record in records}
    print(f"Записей в {CORPUS_PATH}: {len(corpus)}")
    print(f"Записей в {INDEX_PATH}: {len(records)}")
    print(f"Размерности векторов: {dimensions}")


if __name__ == "__main__":
    main()
