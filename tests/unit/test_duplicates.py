import difflib
import json
from typing import Any

import pytest

from eval import duplicates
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
    # Unrelated, 3 top-level statements, and 46 tokens against tidy's 39, so it passes
    # real_quick_ratio (0.92) and is rejected by quick_ratio (0.66).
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


def test_normalize_renames_a_nonlocal_name_with_its_local() -> None:
    # A nonlocal name is a local of the enclosing function, renamed there, so it is renamed
    # in the nonlocal statement too.
    counter = "def f():\n    {n} = 0\n    def inc():\n        nonlocal {n}\n        {n} += 1\n"
    a, b = (normalize(counter.format(n=n) + "    return inc\n") for n in ("count", "hits"))
    assert a == b
    assert "nonlocal v0\n        v0 += 1" in a


def test_near_duplicates_flags_a_shorter_copy_below_0_82() -> None:
    # tally is the first part of the existing tally: 45 tokens against 66, a token-count ratio
    # of 0.68 and a similarity of 0.81. real_quick_ratio, an upper bound of the ratio, lets it
    # through at 0.8.
    new = {
        "new.py::tally": """
def tally(items, field):
    counts = {}
    for item in items:
        counts[item[field]] = counts.get(item[field], 0) + item["n"]
    return counts
"""
    }
    old = {
        "old.py::tally": """
def tally(rows, key):
    totals = {}
    for row in rows:
        totals[row[key]] = totals.get(row[key], 0) + row["n"]
    for name in list(totals):
        if not totals[name]:
            totals.pop(name)
    return totals
"""
    }
    assert near_duplicates(new, old, threshold=0.8) == [("new.py::tally", "old.py::tally", 0.811)]
    assert near_duplicates(new, old) == []


def test_near_duplicates_skips_a_function_too_deep_to_normalize(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A 600-term sum nests past the recursion limit when normalize walks it: such a function is
    # left out with a log line, and the other pairs are still compared.
    deep = "def total(a):\n    x = " + " + ".join(["a"] * 600) + "\n    y = x\n    return y\n"
    flags = near_duplicates({**NEW, "new.py::total": deep}, {**EXISTING, "old.py::total": deep})
    assert [(n, e) for n, e, _ in flags] == [("other.py::tidy", "text.py::normalize_whitespace")]
    logs = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [(log["function"], log["error"].split(":")[0]) for log in logs] == [
        ("old.py::total", "RecursionError"),
        ("new.py::total", "RecursionError"),
    ]


def test_near_duplicates_skips_a_function_it_cannot_unparse(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A non-breaking space inside an f-string expression is valid source, but Python 3.11's
    # unparser cannot write it back without a backslash there (ValueError).
    odd = "def tag(a):\n    x = a\n    y = f\"{'\u00a0' + x}\"\n    return y\n"
    skipped: list[str] = []
    flags = near_duplicates({**NEW, "new.py::tag": odd}, EXISTING, skipped=skipped)
    assert [(n, e) for n, e, _ in flags] == [("other.py::tidy", "text.py::normalize_whitespace")]
    assert skipped == ["new.py::tag"]
    [log] = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert (log["function"], log["error"].split(":")[0]) == ("new.py::tag", "ValueError")


def test_near_duplicates_names_a_function_without_def() -> None:
    with pytest.raises(ValueError, match="x.py::broken"):
        near_duplicates({"x.py::broken": "x = 1\ny = 2\nz = 3\n"}, {})


def test_near_duplicates_builds_no_matcher_for_a_length_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[int] = []
    real = difflib.SequenceMatcher

    def counted(*args: Any, **kwargs: Any) -> difflib.SequenceMatcher[str]:
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(duplicates.difflib, "SequenceMatcher", counted)
    small = "def f(a):\n    x = a\n    y = x\n    return y\n"
    big = "def g(a):\n" + "".join(f"    v{i} = a + {i}\n" for i in range(50)) + "    return a\n"
    # The token counts alone bound the ratio below 0.9, so the pair needs no matcher.
    assert near_duplicates({"n.py::f": small}, {"e.py::g": big}) == []
    assert built == []
    # A pair of equal length still gets one.
    assert near_duplicates({"n.py::f": small}, {"e.py::f": small}) == [("n.py::f", "e.py::f", 1.0)]
    assert built == [1]
