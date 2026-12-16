import csv
import json
import re
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from time import perf_counter_ns

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg
from src.matcher import EMPTY, MANUAL, Matcher, handle_query
from src.parser import NEXT_PRODUCT, SIZE, normalize, parse, requires_seamless
from src.train import digest, read_csv

# Для дополнительной метрики отделяем обозначение трубы от условий поставки.
CONDITIONS = re.compile(
    r"[\s,]+(?=(?:с (?:наружным|внутренним) (?:\w+\s+){0,4}покрытием|дополнительно\b|kc[vu]\s+))",
    re.IGNORECASE,
)


def pipe_names(text):
    names = set()
    for part in NEXT_PRODUCT.split(text):
        name = normalize(CONDITIONS.split(part, maxsplit=1)[0])
        name = SIZE.sub(
            lambda m: "х".join(v.replace(",", ".") for v in m.groups()), name
        )
        name = re.sub(r"(?<=\w)-(?=ту\b|гост\b|к\d{2}\b)", " ", name)
        name = name.strip(" .,;")
        if name:
            names.add(name)
    return names


def write_csv(filename, rows):
    output = cfg.ROOT / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding=cfg.CSV_ENCODING, newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter=cfg.CSV_DELIMITER)
        writer.writeheader()
        writer.writerows(rows)


def wilson(k, n):
    p = k / n
    z = NormalDist().inv_cdf((1 + cfg.CONFIDENCE_LEVEL) / 2)
    center = p + z**2 / (2 * n)
    margin = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    scale = 1 + z**2 / n
    return (center - margin) / scale, (center + margin) / scale


def meets_rule(query, result):
    if not result.replacement:
        return False

    request = parse(query)
    if request is None:
        return False

    required = requires_seamless(request)
    if result.rule_applied != required:
        return False

    if required:
        for text in NEXT_PRODUCT.split(result.replacement):
            part = parse(text)
            if part is None or part.process != cfg.SEAMLESS_CODE:
                return False

    return True


def main():
    frozen = json.loads((cfg.ROOT / cfg.SPLIT_FILE).read_text(encoding="utf-8"))
    test_path = cfg.ROOT / cfg.TEST_FILE

    if digest(test_path) != frozen["outputs_sha256"][cfg.TEST_FILE]:
        raise ValueError("Контрольная сумма закрытого теста изменилась")

    test = read_csv(test_path)
    sizes = frozen["distributions"]
    if (
        len(test) != sizes["test"]["rows"]
        or len(test) + sizes["train"]["rows"] != sizes["prepared"]["rows"]
    ):
        raise ValueError("Размеры выборок не совпадают с данными разбиения")

    references = defaultdict(set)
    for row in test:
        references[row["query_key"]].add(row["replacement"])

    matcher = Matcher.load()
    catalog = {row["replacement"] for row in matcher.index.catalog}
    predictions = []
    for row in test:
        query = row["query"]
        start = perf_counter_ns()
        result = handle_query(matcher, query)
        seconds = (perf_counter_ns() - start) / 1e9
        expected = references[row["query_key"]]
        if result.replacement and result.replacement not in catalog:
            raise ValueError(f"Ответ вне каталога для {row['record_id']}")
        valid = meets_rule(query, result)
        names = pipe_names(result.replacement) if valid else set()
        name_hit = any(names & pipe_names(ref) for ref in expected)
        predictions.append(
            {
                "record_id": row["record_id"],
                "query_key": row["query_key"],
                "query": query,
                "references": json.dumps(sorted(expected), ensure_ascii=False),
                "answer": result.replacement or (MANUAL if query.strip() else EMPTY),
                "source": result.source,
                "rule_applied": int(result.rule_applied),
                "exact_hit": int(valid and result.replacement in expected),
                "name_hit": int(name_hit),
                "seconds": f"{seconds:.9f}",
            }
        )

    write_csv(cfg.PREDICTIONS_FILE, predictions)
    n = len(predictions)
    summary = []
    for field, label in (
        ("exact_hit", "Полный эталон"),
        ("name_hit", "Хотя бы одна труба"),
    ):
        k = sum(row[field] for row in predictions)
        low, high = wilson(k, n)
        summary.append(
            {
                "Критерий": label,
                "Исходных непустых строк": frozen["source_rows"],
                "Исходных полных пар": frozen["full_pairs"],
                "Подготовленных пар": sizes["prepared"]["rows"],
                "Обучающая выборка": sizes["train"]["rows"],
                "Тестовая выборка": n,
                "Правильных ответов": k,
                "Точность, %": f"{100*k/n:.2f}".replace(".", ","),
                f"Интервал Уилсона {cfg.CONFIDENCE_LEVEL:.0%}": f"{low:.2%} … {high:.2%}".replace(
                    ".", ","
                ),
            }
        )
        print(
            f"{label}: {k}/{n} ({k/n:.2%}), "
            f"{cfg.CONFIDENCE_LEVEL:.0%} интервал Уилсона: {low:.2%} … {high:.2%}"
        )
    write_csv(cfg.ACCURACY_FILE, summary)
    times = [float(r["seconds"]) for r in predictions]
    print(
        f"Максимум: {max(times):.9f} с. Случаев ≥ {cfg.MAX_RESPONSE_SECONDS} с: {sum(t >= cfg.MAX_RESPONSE_SECONDS for t in times)}"
    )


if __name__ == "__main__":
    main()
