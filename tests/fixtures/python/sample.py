class Parser:
    """Parse input documents."""

    def __init__(self, root):
        self.root = root

    def parse(self, text):
        return [line.strip() for line in text.splitlines()]


def build_parser(root):
    return Parser(root)


def cached(fn):
    return fn


@cached
def load(path):
    return path
