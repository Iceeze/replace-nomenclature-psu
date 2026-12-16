import re
from dataclasses import dataclass
from decimal import Decimal

from src import config as cfg

NUMBER = r"\d+(?:[.,]\d+)?"
SIZE = re.compile(rf"(?<![\d.,])({NUMBER})\s*[xх×*]\s*({NUMBER})(?![\d.,]\d)")
NAMED_SIZE = re.compile(
    rf"(?:наружный\s+)?диаметр(?:ом)?\s*[=:]?\s*({NUMBER})\s*(?:мм)?[,;\s]+"
    rf"(?:толщина|толщиной)\s+стенки\s*[=:]?\s*({NUMBER})\s*(?:мм)?"
)
WELDED = re.compile(r"\b(?:электросварн\w*|прямошовн\w*|э/св?|эсв?|пш|ош|ew)\b")
SEAMLESS = re.compile(r"\b(?:бесшовн\w*|б/ш|бш)\b|(?<=-)s(?=-)")
CASING = re.compile(r"\b(?:обсадн\w*|обс)\b")
TUBING = re.compile(r"\b(?:нкт\w*|нкм|насосно[- ]компрессорн\w*)\b")
PIPE = re.compile(r"\bтруб[аы]\b")
ACCESSORY = re.compile(
    r"\b(?:муфта\b|диаметр\w*\s+муфт\w*|муфт\w*\s+(?:d\s*=|диаметр)|"
    r"ппу|skin|скин|покрыти\w*|изоляци\w*|дополнительно|трубки)\b"
)
# Делим только для проверки. Перечни ТУ покрытия и общие примечания остаются в тексте.
NEXT_PRODUCT = re.compile(
    r"(?:\s+или\s+|\n+\s*|\s*;\s*)(?=(?:труб[аы]\s+(?!должн|поставля)|нкт\b|нкм\b|"
    rf"насосно-компрессорн|электросварн|бесшовн|э/с|б/ш|{NUMBER}\s*[хx×*]\s*\d))"
    r"|(?<=[\dа-яa-z]),? +(?=труб[аы] (?:обсадн|нкт|бесшовн|электросварн))",
    re.IGNORECASE,
)
STANDARD = re.compile(r"\b(?:гост(?:\s+р)?|ту|ттт)[ -]*\d+(?:[.-][\dа-яa-z]+)+\b")
GRADE = re.compile(
    r"(?<!\w)(?:[кk]\d{2}|09г2с(?:-у)?|17г1с(?:-у)?|13хфа|10г2фбю)(?!\w)"
)
COATING = re.compile(r"\b(наружн|внутренн)\w*\s+(?:[\w-]+\s+){0,3}покрыти\w*")

CLASS_MARK = re.compile(r"(?<!\w)[КK]\d{2}(?!\w)", re.IGNORECASE)
GROUP = re.compile(r"\bгруппа\s+([1-4])\b", re.IGNORECASE)
GROUP_ANSWER = re.compile(
    r"(?:(?<=\bИ)[1-4](?=-)|(?<=\{grade\}-)[1-4](?!\d))", re.IGNORECASE
)


def normalize(text):
    return " ".join(text.casefold().replace("ё", "е").replace("–", "-").split())


@dataclass(frozen=True)
class Product:
    family: str
    process: str
    size: tuple[Decimal, Decimal]
    marks: frozenset[str]
    coatings: frozenset[str]
    other: str
    classes: frozenset[str]
    groups: frozenset[str]
    tubing_grade: tuple[str, str] | None = None


def requires_seamless(product):
    return (
        product.process == cfg.WELDED_CODE and product.size[0] < cfg.SEAMLESS_BELOW_MM
    )


def designation_marks(text, *, catalog):
    """В заявке группа указана словом, в каталоге она входит в обозначение."""
    boundary = (
        r"\b(?:ТУ|ГОСТ|ТТТ|дополнительно)\b"
        if catalog
        else r"\b(?:кроме|исключая|без|дополнительно)\b"
    )
    header = re.split(boundary, text, maxsplit=1, flags=re.IGNORECASE)[0]
    classes = frozenset(
        mark.upper().replace("K", "К") for mark in CLASS_MARK.findall(header)
    )
    if catalog:
        groups = GROUP_ANSWER.findall(CLASS_MARK.sub("{grade}", header))
    else:
        groups = GROUP.findall(header)[:1]
    return classes, frozenset(groups)


def parse(text, *, catalog=False):
    """Выделить обозначение трубы. Все неразобранные условия сохранить для сверки."""

    original = text
    text = normalize(text).lstrip("'")
    head = ACCESSORY.split(text, maxsplit=1)[0]
    dim = SIZE.search(head) or NAMED_SIZE.search(head)
    if not dim:
        return None
    size = tuple(Decimal(n.replace(",", ".")) for n in dim.groups())
    if min(size) <= 0:
        return None
    # Второй размер в том же обозначении без ясной границы изделия неоднозначен.
    for another in SIZE.finditer(head, dim.end()):
        if tuple(Decimal(n.replace(",", ".")) for n in another.groups()) != size:
            return None
    # Способ производства берём из обозначения изделия, а не из примечаний к нему.
    prefix = head[: dim.start()]
    suffix = head[dim.end() :].split(" гост")[0].split(" ту")[0]
    designation = (
        prefix
        + " "
        + re.split(
            r"[,;\n]|\b(?:дополнительно|для|кроме|исключая)\b", suffix, maxsplit=1
        )[0]
    )
    if re.search(r"\bне\s+(?:бесшовн|электросварн)", designation):
        return None
    welded = WELDED.search(designation)
    seamless = SEAMLESS.search(designation)
    if welded and seamless:
        return None
    process = cfg.WELDED_CODE if welded else cfg.SEAMLESS_CODE if seamless else ""
    family = (
        cfg.CASING_FAMILY
        if CASING.search(designation)
        else cfg.TUBING_FAMILY if TUBING.search(designation) else cfg.PIPELINE_FAMILY
    )
    if (
        family == cfg.PIPELINE_FAMILY
        and not process
        and not re.match(r"труба тип [123]-", prefix)
        and not (catalog and prefix.strip() == "труба")
    ):
        return None

    tubing_grade = None
    if family == cfg.TUBING_FAMILY:
        kinds = re.findall(r"\b(?:нктв?|нкм)\b", prefix)
        letter = re.match(r"\s*-\s*([а-я])\b", text[dim.end() :])
        if kinds and letter:
            tubing_grade = (kinds[-1], letter[1])

    tail = text[: dim.start()] + " " + text[dim.end() :]
    for pattern in (PIPE, WELDED, SEAMLESS, CASING):
        tail = pattern.sub(" ", tail, count=1)
    # НКМ и НКТВ сохраняем как самостоятельные технические обозначения.
    tail = re.sub(r"\bнкт\b|\bнасосно[- ]компрессорн\w*", " ", tail)
    # Стандарты покрытия и числа в оговорках не описывают сталь основной трубы.
    primary = re.split(
        r"\b(?:с (?:наружн|внутренн)|покрыти|дополнительно|исключая|кроме|без|не\b)",
        tail,
        maxsplit=1,
    )[0]
    marks = set()
    for pattern in (STANDARD, GRADE):
        for token in pattern.findall(primary):
            marks.add(token.replace(" ", "").replace("k", "к"))
            tail = tail.replace(token, " ", 1)
    coatings = frozenset(COATING.findall(text))
    # Только простое требование к стороне покрытия можно проверить по одному признаку.
    # Слойность, номер конструкции, отрицания и другие условия остаются в other.
    tail = re.sub(r"\b(?:с |и )?(?:наружным|внутренним) покрытием\b", " ", tail)
    tail = re.sub(r"\bсталь\b|\bмарка стали\b", " ", tail)
    return Product(
        family,
        process,
        size,
        frozenset(marks),
        coatings,
        normalize(tail).strip(" ,;-"),
        *designation_marks(original, catalog=catalog),
        tubing_grade=tubing_grade,
    )
