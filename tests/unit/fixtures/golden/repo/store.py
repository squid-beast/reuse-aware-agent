import utils


class Store:
    # Its methods share their names with str, list and dict methods.
    def __init__(self, items: list[str]) -> None:
        self.items = items

    def get(self, key: str = "0") -> str:
        return self.items[int(key)]

    def append(self, item: str) -> None:
        self.items = [*self.items, item]

    def lower(self) -> list[str]:
        return [utils.normalize(item) for item in self.items]

    def describe(self, s: str, x: list[str], y: str, **kwargs: str) -> str:
        return kwargs.get("s", s) + kwargs.get("y", y)
