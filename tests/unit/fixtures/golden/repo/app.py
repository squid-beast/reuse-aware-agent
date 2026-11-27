from utils import Bag, normalize


def clean(text: str) -> str:
    return normalize(text)


def shout(text: str) -> str:
    return text.upper()


def where(parts: list[str]) -> str:
    return "/".join(parts)


class Box(Bag):
    def __init__(self, items: list[str]) -> None:
        self.items = items

    def helper(self) -> list[str]:
        # Same name as the top-level helper the T03 patch adds to this file.
        return self.items
