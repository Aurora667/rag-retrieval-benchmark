
import sqlite3
import json
from pathlib import Path

import numpy as np

from dashscope_embedding import DashScopeEmbeddingFunction


class CachedDashScopeEmbeddingFunction(
    DashScopeEmbeddingFunction
):

    def __init__(
        self,
        cache_path="experiment_cache/embeddings.sqlite3"
    ):
        super().__init__()

        self.dimension = 1024

        self.cache_hits = 0
        self.api_vectors = 0

        # Distinguish different embedding configurations
        self.namespace = json.dumps([
            str(self.client.base_url),
            self.model,
            self.dimension
        ])

        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(path)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                namespace TEXT NOT NULL,
                text TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (namespace, text)
            )
        """)

        self.conn.commit()

    def __call__(self, input):

        texts = list(input)

        vectors = {}
        missing = []

        # 1. Read existing embeddings
        for text in dict.fromkeys(texts):

            row = self.conn.execute(
                """
                SELECT vector FROM embeddings
                WHERE namespace = ? AND text = ?
                """,
                (self.namespace, text)
            ).fetchone()

            if row is not None:

                vector = np.frombuffer(
                    row[0],
                    dtype="<f4"
                )

                if len(vector) != self.dimension:
                    raise ValueError(
                        "Cached embedding dimension mismatch"
                    )

                vectors[text] = vector.tolist()
                self.cache_hits += 1

            else:
                missing.append(text)

        # 2. Embed missing texts
        for start in range(
            0, len(missing), self.batch_size
        ):

            batch = missing[
                start:start + self.batch_size
            ]

            batch_vectors = super().__call__(batch)

            if len(batch_vectors) != len(batch):
                raise RuntimeError(
                    "Embedding count mismatch"
                )

            rows = []

            for text, vector in zip(
                batch, batch_vectors
            ):

                array = np.asarray(
                    vector,
                    dtype="<f4"
                )

                if array.shape != (self.dimension,):
                    raise ValueError(
                        "Embedding dimension mismatch"
                    )

                if not np.isfinite(array).all():
                    raise ValueError(
                        "Invalid embedding values"
                    )

                vectors[text] = array.tolist()

                rows.append((
                    self.namespace,
                    text,
                    array.tobytes()
                ))

            # 3. Save embeddings after each batch
            with self.conn:

                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO embeddings
                    (namespace, text, vector)
                    VALUES (?, ?, ?)
                    """,
                    rows
                )

            self.api_vectors += len(batch)

        # 4. Restore original input order
        return [vectors[text] for text in texts]

    def count(self):

        return self.conn.execute(
            """
            SELECT COUNT(*) FROM embeddings
            WHERE namespace = ?
            """,
            (self.namespace,)
        ).fetchone()[0]

    def reset_stats(self):

        self.cache_hits = 0
        self.api_vectors = 0

    def close(self):

        self.conn.close()
        super().close()
