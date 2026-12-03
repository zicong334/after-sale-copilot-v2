"""BGE 语义向量化模块（支持 OpenAI 兼容 Serving API、本地 SentenceTransformer 与离线测试替身）。

支持三种运行模式：
1. ``openai_compatible``（推荐生产方案）：调用部署好的 BGE Embedding 服务（如 BAAI/bge-m3 via vLLM/Xinference/硅基流动）；
2. ``sentence_transformers``：本地加载 ``BAAI/bge-small-zh-v1.5`` / ``BAAI/bge-m3``；
3. ``local_stub``：仅用于离线单测与 CI，零外部依赖、确定性输出归一化向量。
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import httpx
import numpy as np

from app.settings import AppSettings


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """返回 shape=(len(texts), dim) 且已 L2 归一化的 float32 矩阵。"""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """返回 shape=(dim,) 且已 L2 归一化的 float32 向量。"""
        ...


class OpenAICompatibleBGEEmbedder:
    """标准 OpenAI 兼容 `/embeddings` 客户端（对接 BAAI/bge-m3 等开源语义向量模型）。"""

    def __init__(self, *, model_name: str, base_url: str, api_key: str = "", timeout_s: float = 20.0) -> None:
        self.model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self.dim = 1024

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        resp = httpx.post(
            f"{self._base_url}/embeddings",
            headers=headers,
            json={"model": self.model_name, "input": list(texts)},
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        mat = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        self.dim = int(mat.shape[1])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class LocalSentenceTransformerEmbedder:
    """本地加载开源 BGE 模型（需安装 sentence-transformers）。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(dim_fn())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class DeterministicTestEmbedder:
    """离线测试用向量替身（仅在 APP_ENV=test 且无外部向量服务时使用）。"""

    _TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{1,2}|[a-z0-9]+")

    def __init__(self, model_name: str = "BAAI/bge-m3 (test-stub)", dim: int = 256) -> None:
        self.model_name = model_name
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = str(text or "").lower()
        # 字符级 2-gram + 词元投影，保证单测环境中文语义检索稳定可复现
        tokens = self._TOKEN_RE.findall(clean)
        chars = [c for c in clean if "\u4e00" <= c <= "\u9fff"]
        bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
        for tok in tokens + bigrams:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def build_embedder(settings: AppSettings) -> Embedder:
    """按当前环境配置构建 BGE Embedder。

    支持：
    - 显式配置了 embedding_base_url 时启用 OpenAI 兼容服务（兼容云端带 Key 服务及本地无鉴权 Ollama/vLLM/Xinference）；
    - embedding_provider == sentence_transformers 时本地加载开源权重；
    - 未配置服务地址时优雅回退本地测试替身（--strict-real 模式会拦截 stub）。
    """
    if settings.embedding_provider == "openai_compatible" and settings.embedding_base_url:
        return OpenAICompatibleBGEEmbedder(
            model_name=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
        )
    if settings.embedding_provider == "sentence_transformers":
        return LocalSentenceTransformerEmbedder(settings.embedding_model)
    return DeterministicTestEmbedder(model_name=f"{settings.embedding_model} (test-stub)")
