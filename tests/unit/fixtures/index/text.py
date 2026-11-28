# T05's functions. Each distractor shares one or two words with the query "strip and lowercase
# whitespace"; "whitespace" reaches normalize_whitespace only through its name, split into words.


def normalize_whitespace(text: str) -> str:
    """Strip the ends, collapse inner runs of spaces to one and lowercase the text."""
    return " ".join(text.split()).lower()


def strip_comments(source: str) -> str:
    """Strip comments and blank lines from source."""
    return source


def lowercase_keys(mapping: dict) -> dict:
    """Return a copy of mapping with lowercase keys."""
    return mapping


class Tokenizer:
    def split_words(self, text: str) -> list:
        """Split text on whitespace."""
        return text.split()
