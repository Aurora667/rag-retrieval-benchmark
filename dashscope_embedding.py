from pathlib import Path

import os

from dotenv import load_dotenv
from openai import OpenAI


class DashScopeEmbeddingFunction:

    def __init__(self):
        load_dotenv(Path(__file__).resolve().parent / ".env")

        self.model = os.environ["DASHSCOPE_EMBEDDING_MODEL"]
        self.batch_size = 10
        self.dimension = None

        self.client = OpenAI(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.environ["DASHSCOPE_BASE_URL"],
            timeout=60.0,
            max_retries=2
        )

    def __call__(self, input):
        texts = list(input)
        vectors = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                encoding_format="float"
            )

            items = sorted(
                response.data,
                key=lambda item: item.index
            )

            if [item.index for item in items] != list(range(len(batch))):
                raise RuntimeError("Invalid embedding response indices")

            for item in items:
                vector = item.embedding

                if self.dimension is None:
                    self.dimension = len(vector)

                if len(vector) != self.dimension:
                    raise ValueError("Embedding dimension mismatch")

                vectors.append(vector)

        return vectors

    def close(self):
        self.client.close()
