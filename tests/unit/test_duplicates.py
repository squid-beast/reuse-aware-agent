import pytest

from eval.duplicates import near_duplicates, normalize

EXISTING = {
    "text.py::normalize_whitespace": '''
def normalize_whitespace(text, collapse=True):
    """Strip the text and lowercase it."""
    cleaned = text.strip().lower()
    if collapse:
        cleaned = " ".join(cleaned.split())
    return cleaned
''',
    "net.py::fetch_retry": """
def fetch_retry(url, attempts):
    for i in range(attempts):
        resp = session.get(url, timeout=TIMEOUT)
        if resp.status_code == 200:
            return resp.json()
        time.sleep(2**i)
    raise RuntimeError(url)
""",
    "model.py::lazy_cache": """
def lazy_cache(self):
    if self._cache is None:
        self._cache = build()
    return self._cache
""",
    # Unrelated, 3 top-level statements, and 46 tokens against tidy's 39, so it passes the
    # token-count prefilter and real_quick_ratio (0.92) and is rejected by quick_ratio (0.66).
    "text.py::tally_words": """
def tally_words(path):
    totals = {}
    for word in open(path).read().split():
        totals[word] = totals.get(word, 0) + 1
    return sorted(totals)
""",
    "model.py::get_name": """
def get_name(self):
    return self.name
""",
}

NEW = {
    "other.py::tidy": '''
def tidy(s, squash=True):
    """Lowercases and trims; a different docstring."""
    out = s.strip().lower()
    if squash:
        out = " ".join(out.split())
    return out
''',
    "other.py::lazy_make": """
def lazy_make(self):
    if self._cache is None:
        self._cache = make()
    return self._cache
""",
    "other.py::name_of": """
def name_of(self):
    return self.name
""",
}


def test_T07_renamed_copy_flagged() -> None:
    flags = near_duplicates(NEW, EXISTING)
    assert [(n, e) for n, e, _ in flags] == [("other.py::tidy", "text.py::normalize_whitespace")]
    assert flags[0][2] >= 0.9
    # lazy_make is 2 top-level statements (3 nested) and near-identical to lazy_cache: skipped,
    # so the minimum counts top-level body statements only.


def test_normalize_renames_locals_and_drops_docstrings() -> None:
    a = normalize('def f(x):\n    """d"""\n    y = x.strip()\n    return y\n')
    b = normalize("def f(q):\n    z = q.strip()\n    return z\n")
    assert a == b
    assert "strip" in a


def test_normalize_renames_except_as_and_keeps_globals_and_nested_defs() -> None:
    a = normalize(
        "def f(x):\n    try:\n        y = x()\n    except ValueError as err:\n"
        "        return err\n    return y\n"
    )
    b = normalize(
        "def f(q):\n    try:\n        z = q()\n    except ValueError as boom:\n"
        "        return boom\n    return z\n"
    )
    assert a == b
    assert "err" not in a and "as v" in a

    g = normalize("def f(x):\n    global c\n    c = x\n    def inner(y):\n        return y\n")
    assert "global c\n    c = v0" in g and "def inner(v1)" in g


def test_near_duplicates_names_a_function_without_def() -> None:
    with pytest.raises(ValueError, match="x.py::broken"):
        near_duplicates({"x.py::broken": "x = 1\ny = 2\nz = 3\n"}, {})
