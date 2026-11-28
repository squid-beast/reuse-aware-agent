import re

from sklearn.feature_extraction.text import TfidfVectorizer

from eval.golden_reuse import Func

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
