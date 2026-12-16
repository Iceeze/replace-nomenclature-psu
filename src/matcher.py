import re
from dataclasses import dataclass
from math import isfinite

import torch

from src import config as cfg
from src.parser import GRADE, NEXT_PRODUCT, parse, requires_seamless
from src.train import SearchIndex

MANUAL = "Требуется ручная проверка"
EMPTY = "Введите наименование трубы."
RULE_NOTE = f"Применено правило: электросварная труба диаметром менее {cfg.SEAMLESS_BELOW_MM} мм заменена бесшовной."

NEAREST = "Ближайшая позиция по виду и размеру. Проверьте сталь, покрытие и ГОСТ/ТУ."
UNKNOWN_PROCESS = "способ производства не подтверждён"


def covers(request, evidence):
    """Проверить явно указанные условия, сохраняя буквальное значение сложных оговорок."""
    if not request.marks <= evidence.marks or not request.coatings <= evidence.coatings:
        return False

    requested_grades = {m for m in request.marks if GRADE.fullmatch(m)}

    for grade in evidence.marks - requested_grades:
        if GRADE.fullmatch(grade) and any(
            g.startswith("к") == grade.startswith("к") for g in requested_grades
        ):
            return False

    if request.other == evidence.other:
        return True

    qualification = (
        r"\b(?:без|не(?!\s+(?:менее|более)\s+\d)|кроме|исключая|или|по запросу)\b"
    )

    return not request.other and not re.search(qualification, evidence.other)


def compatible(request, part, process):
    """Исключить другой тип, размер и явные конфликты класса или группы."""

    if not part or part.size != request.size or part.family != request.family:
        return False

    if process and part.process and part.process != process:
        return False

    if (
        len(request.classes) == 1
        and part.classes
        and request.classes.isdisjoint(part.classes)
    ):
        return False

    return not (
        request.groups and part.groups and request.groups.isdisjoint(part.groups)
    )


@dataclass(frozen=True)
class Match:
    replacement: str = ""
    rule_applied: bool = False
    source: str = "ручная проверка"


class Matcher:
    def __init__(self, index):
        self.index = index
        self.parts = [
            [
                parse(part, catalog=True)
                for part in NEXT_PRODUCT.split(row["replacement"])
            ]
            for row in index.catalog
        ]

    @classmethod
    def load(cls):
        torch.set_num_threads(min(cfg.MAX_CPU_THREADS, torch.get_num_threads()))
        return cls(SearchIndex())

    def match(self, query):
        request = parse(query)
        if not request or NEXT_PRODUCT.search(query):
            return Match()

        short = re.sub(r"\s+или\s+эквивалент\.?\s*$", "", query, flags=re.IGNORECASE)
        conditions = (parse(short) if short != query else None) or request
        rule = requires_seamless(request)
        process = cfg.SEAMLESS_CODE if rule else request.process
        confirmed, nearest, unknown = [], [], []

        for i, parts in enumerate(self.parts):
            if not all(compatible(request, part, process) for part in parts):
                continue
            if process and any(not part.process for part in parts):
                # Для электросварных труб ниже порога бесшовность обязательна.
                if not rule:
                    unknown.append(i)
                continue
            nearest.append(i)
            if all(covers(conditions, part) for part in parts):
                confirmed.append(i)

        eligible = confirmed or nearest or unknown
        if not eligible:
            return Match()

        if request.tubing_grade:
            preferred = [
                i
                for i in eligible
                if all(
                    part.tubing_grade == request.tubing_grade
                    and part.coatings == request.coatings
                    for part in self.parts[i]
                )
            ]
            eligible = preferred or eligible

        scores = self.index.scores(query, eligible)
        # При равенстве argmax выбирает первый максимум в порядке каталога.
        winner = scores.argmax()
        if not isfinite(scores[winner]):
            return Match()

        best = self.index.catalog[eligible[winner]]
        source = "подбор по условиям" if confirmed else "ближайшая позиция"
        if not nearest:
            source = UNKNOWN_PROCESS

        return Match(
            best["replacement"],
            rule,
            source,
        )


def handle_query(matcher, query):
    """Общий обработчик CLI и оценки, включая окончание вывода в терминал."""

    result = matcher.match(query)

    if query.strip():
        print(f"Исходный запрос: {query}")
        print(result.replacement or MANUAL)

        if result.source == "ближайшая позиция":
            print(NEAREST)
        elif result.source == UNKNOWN_PROCESS:
            print(
                "Способ производства не подтверждён. Проверьте его и остальные условия заявки вручную."
            )
        if result.rule_applied:
            print(RULE_NOTE)
    else:
        print(EMPTY)

    print(end="", flush=True)
    return result
