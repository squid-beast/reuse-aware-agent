import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from eval.golden_reuse import Func

# The code embedding model and the one commit whose remote code was read (ADR 0002).
MODEL = "nomic-ai/CodeRankEmbed"
REVISION = "3c4b60807d71f79b43f3c4363786d9493691f8b1"
# CodeRankEmbed's task instruction for queries; documents get none (ADR 0002).
QUERY_PREFIX = "Represent this query for searching relevant code: "
# Texts are cut to this many tokens (ADR 0002).
MAX_SEQ_LENGTH = 512

# A word starts inside an identifier after a lowercase letter or digit (get|HTTP) and at the
# last capital of a run of capitals followed by a lowercase letter (HTTP|Response).
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def doc_text(f: Func) -> str:
    """Return the text `f` is ranked by, one part per line.

    The name and the qualname come first as lowercase words, split on `_` and camelCase
    (`getHTTPResponse_code` gives `get http response code`), then the signature and the
    docstring as they are.
    """
    return "\n".join([_words(f.name), _words(f.qualname), f.signature, f.doc])


def _words(identifier: str) -> str:
    return " ".join(_CAMEL.sub(" ", identifier).replace("_", " ").split()).lower()


class TfidfRetriever:
    """Ranks `funcs` against a query by the cosine similarity of TF-IDF vectors of doc_text.

    Equal scores are ordered by (path, line). Raises ValueError for an empty `funcs`.
    """

    def __init__(self, funcs: list[Func]) -> None:
        if not funcs:
            raise ValueError("no function to rank")
        # Sorted once, so the stable sort in top_k breaks ties by (path, line).
        self.funcs = sorted(funcs, key=lambda f: (f.path, f.line))
        # No stop-word list: scikit-learn's English one drops words that name code (get, find,
        # call, first, empty). sublinear_tf: a name repeated in its qualname and signature
        # counts less than linearly.
        self.vectorizer = TfidfVectorizer(sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([doc_text(f) for f in self.funcs])

    def top_k(self, query: str, k: int = 5) -> list[Func]:
        """Return the `k` functions most similar to `query`, best first; all of them if fewer.

        Raises ValueError when k < 1, and when `query` shares no term with the functions, as
        every score would then be 0 and the order would mean nothing.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            raise ValueError(f"query shares no term with the functions: {query[:80]!r}")
        # Rows and query have unit l2 norm (the vectorizer's default), so the dot product is the
        # cosine similarity.
        scores = (self.matrix @ vector.T).toarray().ravel()
        order = sorted(range(len(self.funcs)), key=lambda i: -scores[i])
        return [self.funcs[i] for i in order[:k]]


class Encoder(Protocol):
    """Turns texts into vectors: one row per text, in order."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """The sentence-transformers model `model_name` at the commit `revision`, on the CPU.

    Texts are cut at MAX_SEQ_LENGTH tokens and get no prompt. Needs the embeddings group.
    Raises ValueError for any model or revision other than MODEL at REVISION.
    """

    def __init__(self, model_name: str, revision: str) -> None:
        # trust_remote_code runs the repository's code, so only the commit read for ADR 0002.
        if (model_name, revision) != (MODEL, REVISION):
            raise ValueError(f"remote code is trusted only for {MODEL} at {REVISION}")
        # Imported here: the embeddings group is optional, and CI installs without it.
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        # A folder of the commit, not the Hub name: given a name, the model's own from_pretrained
        # downloads the weights without the revision, from main. trust_remote_code runs that
        # commit's NomicBert code, read for ADR 0002.
        folder = snapshot_download(model_name, revision=revision)
        self.model = SentenceTransformer(folder, trust_remote_code=True, device="cpu")
        self.model.max_seq_length = MAX_SEQ_LENGTH
        net = self.model[0].auto_model

        def extended_mask(mask: torch.Tensor, *_: object) -> torch.Tensor:
            # transformers 4's ModuleUtilsMixin.get_extended_attention_mask for an encoder: 0 on a
            # token, the dtype's minimum on padding, broadcast over heads and query positions.
            if mask.dim() != 2:
                raise ValueError(f"expected a 2-D attention mask, got {mask.dim()}-D")
            return (1.0 - mask[:, None, None, :].to(net.dtype)) * torch.finfo(net.dtype).min

        # The pinned NomicBert code calls that method, and transformers 5 no longer has it.
        net.get_extended_attention_mask = extended_mask

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per text, as a 2-D array."""
        # An explicit empty prompt: the model saves QUERY_PREFIX as its "query" prompt, and the
        # retriever adds it itself, so it must not come twice.
        return self.model.encode(texts, prompt="")


class EmbeddingRetriever:
    """Ranks `funcs` against a query by the cosine similarity of embeddings of doc_text.

    The query is encoded with QUERY_PREFIX in front, the functions as they are. `encoder`
    defaults to SentenceTransformerEncoder(model_name, revision), loaded when first needed.
    With `cache_dir`, function vectors are kept there per model (model_name, revision and
    MAX_SEQ_LENGTH), keyed by the sha256 of those and doc_text, so a function unchanged between
    base commits is encoded once; give a custom `encoder` a model_name of its own there. Equal
    scores are ordered by (path, line). Raises ValueError for an empty `funcs`.
    """

    def __init__(
        self,
        funcs: list[Func],
        encoder: Encoder | None = None,
        model_name: str = MODEL,
        revision: str = REVISION,
        cache_dir: Path | None = None,
    ) -> None:
        if not funcs:
            raise ValueError("no function to rank")
        # Sorted once, so the stable sort in top_k breaks ties by (path, line).
        self.funcs = sorted(funcs, key=lambda f: (f.path, f.line))
        self.encoder = encoder
        self.model_name = model_name
        self.revision = revision
        texts = [doc_text(f) for f in self.funcs]
        self.matrix = self._cached(texts, cache_dir) if cache_dir else self._encode(texts)

    def top_k(self, query: str, k: int = 5) -> list[Func]:
        """Return the `k` functions most similar to `query`, best first; all of them if fewer.

        Raises ValueError when k < 1.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        scores = self.scores(query)
        order = sorted(range(len(self.funcs)), key=lambda i: -scores[i])
        return [self.funcs[i] for i in order[:k]]

    def scores(self, query: str) -> np.ndarray:
        """Return the cosine similarity of `query` to each of `self.funcs`, in that order."""
        # Rows and query have unit l2 norm, so the dot product is the cosine similarity.
        return self.matrix @ self._encode([QUERY_PREFIX + query])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.encoder is None:
            self.encoder = SentenceTransformerEncoder(self.model_name, self.revision)
        vectors = np.asarray(self.encoder.encode(texts), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise ValueError(f"encoder gave shape {vectors.shape} for {len(texts)} texts")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # A zero vector has no direction, and a non-finite one no length.
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("encoder gave a zero or non-finite vector")
        return vectors / norms

    def _cached(self, texts: list[str], cache_dir: Path) -> np.ndarray:
        model = [self.model_name, self.revision, str(MAX_SEQ_LENGTH)]
        keys_file = cache_dir / f"{_sha256(model)}.json"
        rows_file = keys_file.with_suffix(".npy")
        keys: list[str] = []
        rows = np.empty((0, 0), dtype=np.float32)
        if keys_file.exists():
            keys = json.loads(keys_file.read_text(encoding="utf-8"))
            # Mapped, so only the rows this retriever needs are read from disk.
            rows = np.load(rows_file, mmap_mode="r")
            if len(rows) < len(keys):
                raise ValueError(f"{rows_file} has {len(rows)} rows for {len(keys)} keys")
            # The rows are replaced before the keys, so a crash between the two leaves rows no
            # key names yet; they are dropped here.
            rows = rows[: len(keys)]
        wanted = [_sha256([*model, text]) for text in texts]
        known = set(keys)
        # One entry per new key, in order: equal texts are encoded once.
        new = {key: text for key, text in zip(wanted, texts, strict=True) if key not in known}
        if new:
            vectors = self._encode(list(new.values()))
            rows = np.concatenate([rows, vectors]) if keys else vectors
            keys = keys + list(new)
            # ponytail: one writer at a time, and the whole matrix is rewritten on each addition;
            # a lock file and appended shards if runs go parallel or the cache grows slow.
            cache_dir.mkdir(parents=True, exist_ok=True)
            _replace(rows_file, lambda f: np.save(f, rows))
            _replace(keys_file, lambda f: f.write(json.dumps(keys).encode()))
        row = {key: i for i, key in enumerate(keys)}
        return np.asarray(rows[[row[key] for key in wanted]])


def _sha256(parts: list[str]) -> str:
    # JSON keeps the parts apart, whatever characters a docstring holds.
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _replace(path: Path, write: Callable[[BinaryIO], object]) -> None:
    # Written beside the target, then renamed over it: a crash mid-write never leaves a
    # truncated file that a later run would trust.
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("wb") as f:
        write(f)
    os.replace(tmp, path)
