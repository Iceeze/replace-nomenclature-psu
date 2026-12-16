import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.matcher import Matcher, handle_query


def main():
    matcher = Matcher.load()
    try:
        query = input("Введите наименование МТР: ")
    except EOFError:
        query = ""
    handle_query(matcher, query)


if __name__ == "__main__":
    main()
