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
    "other.py::name_of": """
def name_of(self):
    return self.name
""",
}


def test_T07_renamed_copy_flagged() -> None:
    flags = near_duplicates(NEW, EXISTING)
    assert [(n, e) for n, e, _ in flags] == [("other.py::tidy", "text.py::normalize_whitespace")]
    assert flags[0][2] >= 0.9


def test_normalize_renames_locals_and_drops_docstrings() -> None:
    a = normalize('def f(x):\n    """d"""\n    y = x.strip()\n    return y\n')
    b = normalize("def f(q):\n    z = q.strip()\n    return z\n")
    assert a == b
    assert "strip" in a
