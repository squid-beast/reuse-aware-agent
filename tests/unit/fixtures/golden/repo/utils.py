# The fixture repo's own helpers. Several share a name with a builtin, a standard-library or a
# third-party function, so a test can show that a call to those is not counted as reuse.


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def join(*parts: str) -> str:
    # Same name as os.path.join.
    return "/".join(parts)


def asarray(values: list[str]) -> list[str]:
    # Same name as numpy.asarray.
    return list(values)


def get(key: str = "") -> str:
    # Same name as dict.get.
    return key


class Bag:
    def __init__(self, items: list[str]) -> None:
        self.items = items

    def len(self) -> int:
        # Same name as the builtin len.
        return len(self.items)
