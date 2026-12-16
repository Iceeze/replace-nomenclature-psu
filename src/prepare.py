import hashlib
import json
import random
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg
from src.config import BOOKS, CATEGORIES, COLUMNS, SHEETS, TEST_PERCENT

PRODUCT_START = re.compile(
    r"Труб[аы] (?:бесшовн\w*|электросварн\w*|обсадн\w*|НКТ\w*|НКМ|ПШ|ОШ)\b",
    re.IGNORECASE,
)


def category_of(query):
    name = query.lstrip().casefold()
    if re.match(r"труб[аы]\s+обсадн", name):
        return cfg.CASING_FAMILY
    if re.match(
        r"труб[аы]\s+(?:нкт|нкм|насосно-компрессорн)|насосно-компрессорные трубы", name
    ):
        return cfg.TUBING_FAMILY
    if re.match(r"труб[аы]\s+(?:бесшовн|электросварн|пш-|ош-|тип\s+\d)", name):
        return cfg.PIPELINE_FAMILY
    return ""


def present(value):
    return pd.notna(value) and (not isinstance(value, str) or bool(value.strip()))


def read_sheet_data(path):
    """Вернуть DataFrame с исходными типами A/B и границами табличных данных."""

    parts, stats = [], []
    with pd.ExcelFile(path, engine="openpyxl") as book:
        for sheet in SHEETS:
            if sheet not in book.sheet_names:
                raise ValueError(f"{path.name}: отсутствует лист «{sheet}»")
            data = book.parse(sheet, dtype=object, keep_default_na=False)
            if tuple(data.columns[:2]) != COLUMNS:
                raise ValueError(
                    f"{path.name}, {sheet}: ожидаются колонки A/B {COLUMNS}, получены {list(data.columns[:2])}"
                )
            data = data.iloc[:, :2].copy()
            data.columns = ["query_raw", "replacement_raw"]
            a, b = (data[col].map(present).astype(bool) for col in data.columns)
            occupied = a | b
            data = data.loc[occupied].copy()
            data.insert(0, "excel_row", data.index + 2)
            data.insert(0, "sheet", sheet)
            data.insert(0, "book", path.name)
            data.insert(
                0, "record_id", [f"{path.name}|{sheet}|{i}" for i in data.excel_row]
            )
            parts.append(data)
            stats.append(
                {
                    "book": path.name,
                    "sheet": sheet,
                    "source_rows": len(data),
                    "full_pairs": int((a & b).sum()),
                    "only_query": int((a & ~b).sum()),
                    "only_replacement": int((~a & b).sum()),
                    "internal_empty": (
                        int(data.index.max() + 1 - len(data)) if len(data) else 0
                    ),
                }
            )
    return pd.concat(parts, ignore_index=True), stats


def restore_separators(text):
    # В этих книгах второе изделие начинается после номера норматива
    # либо с новой строки. Условие «Труба должна…» не является изделием.
    starts = list(PRODUCT_START.finditer(text))
    inserts = []
    for match in starts[1:]:
        pos = match.start()
        prefix = text[:pos]
        if re.search(r"\bили\s*$", prefix, re.IGNORECASE):
            continue
        if prefix.endswith(("\n", "\r")) or re.search(r"\d[ ]*$", prefix):
            inserts.append(pos)
    for pos in reversed(inserts):
        spacer = "" if text[pos - 1].isspace() else " "
        text = text[:pos] + spacer + "или " + text[pos:]
    return text


def clean_replacement(value):
    """Исправить пробелы и запятые, сохранив переносы строк и десятичные числа."""
    text = re.sub(r"[ \t\u00a0]+", " ", value)
    text = re.sub(r"(?:^|(?<=[\r\n])) +| +(?=[\r\n]|\Z)", "", text)
    text = re.sub(r" +(?=,)", "", text)
    text = re.sub(r",(?: *,)+", ",", text)
    return restore_separators(re.sub(r",(?=[\r\n]*\Z)", "", text))


def prepare_pairs(original):
    valid = (
        original.query_raw.map(present)
        & original.replacement_raw.map(present)
        & ~original.query_raw.map(lambda value: isinstance(value, date))
    )
    pairs = original.loc[valid, ["record_id", "book", "sheet", "excel_row"]].copy()
    queries = original.loc[valid, "query_raw"].astype(str)
    pairs["category"] = queries.map(category_of)
    pairs["query"] = queries
    pairs["query_key"] = queries.map(lambda text: " ".join(text.casefold().split()))
    pairs["replacement"] = (
        original.loc[valid, "replacement_raw"].astype(str).map(clean_replacement)
    )
    pairs = pairs.loc[pairs.replacement != ""]
    if pairs.empty:
        raise ValueError("После очистки не осталось полных пар")
    if not pairs.category.isin(CATEGORIES).all():
        raise ValueError("Не удалось определить категорию одной из труб")
    return pairs.drop_duplicates(["query", "replacement"]), len(pairs)


def split_keys(groups):
    """Отбирать группы только по категории и числу входящих пар."""
    if groups.groupby("query_key").category.nunique().gt(1).any():
        raise ValueError("Один ключ запроса имеет несколько категорий")
    if groups.query_key.nunique() < 2:
        raise ValueError("Для разбиения нужны хотя бы два различных запроса")
    counts = groups.groupby(["category", "query_key"], sort=True).size()
    strata = {
        c: list(counts[c].items())
        for c in CATEGORIES
        if c in counts.index.get_level_values(0)
    }
    sizes = {c: sum(n for _, n in entries) for c, entries in strata.items()}
    total = sum(sizes.values())
    target_total = min(total - 1, max(1, (TEST_PERCENT * total + 50) // 100))
    quotas = {c: TEST_PERCENT * n // 100 for c, n in sizes.items()}
    remainder_order = sorted(sizes, key=lambda c: -(TEST_PERCENT * sizes[c] % 100))
    for c in remainder_order[: target_total - sum(quotas.values())]:
        quotas[c] += 1
    best = None
    rng = random.Random(cfg.SPLIT_SEED)
    for trial in range(cfg.SPLIT_TRIALS):
        selected, selected_sizes = set(), {}
        for category, entries in strata.items():
            order = entries.copy()
            rng.shuffle(order)
            size = 0
            for key, n in order:
                if abs(size + n - quotas[category]) < abs(size - quotas[category]):
                    selected.add(key)
                    size += n
            selected_sizes[category] = size
        n_test = sum(selected_sizes.values())
        if not selected:
            category, key = min(
                counts.items(), key=lambda item: abs(item[1] - target_total)
            )[0]
            selected.add(key)
            n_test = selected_sizes[category] = int(counts[category, key])
        score = (
            abs(100 * n_test - TEST_PERCENT * total),
            sum(
                abs(100 * n - TEST_PERCENT * sizes[c])
                for c, n in selected_sizes.items()
            ),
        )
        if best is None or score < best[0]:
            best = (score, selected, trial)
    if best is None:
        raise ValueError("Не удалось получить непустые train и test")
    return best[1], best[2]


def make_catalog(train):
    catalog = train.drop_duplicates("replacement")[["replacement", "record_id"]].copy()
    catalog = catalog.rename(columns={"record_id": "train_record_id"})
    catalog.insert(
        0,
        "candidate_id",
        [
            "c-" + hashlib.sha256(k.encode()).hexdigest()[:20]
            for k in catalog.replacement
        ],
    )
    if not catalog.candidate_id.is_unique:
        raise ValueError("Коллизия идентификаторов каталога")
    return catalog


def distribution(frame):
    counts = frame.category.value_counts()
    return {
        "rows": len(frame),
        "categories": {
            c: {
                "count": int(counts.get(c, 0)),
                "percent": round(100 * counts.get(c, 0) / len(frame), 3),
            }
            for c in CATEGORIES
        },
    }


def run(dataset, destination):
    tables, sheets = [], []
    for filename in BOOKS:
        table, stats = read_sheet_data(dataset / filename)
        tables.append(table)
        sheets.extend(stats)
    original = pd.concat(tables, ignore_index=True)
    prepared, full_pairs = prepare_pairs(original)
    selected, trial = split_keys(prepared[["query_key", "category"]])
    mask = prepared.query_key.isin(selected)
    train, test = prepared.loc[~mask], prepared.loc[mask]
    catalog = make_catalog(train)
    outputs = {
        cfg.PREPARED_FILE: prepared,
        cfg.TRAIN_FILE: train,
        cfg.TEST_FILE: test,
        cfg.CATALOG_FILE: catalog,
    }
    meta = {
        "source_rows": len(original),
        "full_pairs": full_pairs,
        "excluded": len(original) - full_pairs,
        "duplicates": full_pairs - len(prepared),
        "seed": cfg.SPLIT_SEED,
        "trials": cfg.SPLIT_TRIALS,
        "selected_trial_zero_based": trial,
        "test_target_percent": TEST_PERCENT,
        "test_actual_percent": round(100 * len(test) / len(prepared), 4),
        "inputs_sha256": {
            f: hashlib.sha256((dataset / f).read_bytes()).hexdigest() for f in BOOKS
        },
        "sheets": sheets,
        "distributions": {
            name: distribution(frame)
            for name, frame in (
                ("prepared", prepared),
                ("train", train),
                ("test", test),
            )
        },
        "query_groups": {
            k: int(v.query_key.nunique())
            for k, v in [("prepared", prepared), ("train", train), ("test", test)]
        },
        "catalog_size": len(catalog),
    }
    meta["outputs_sha256"] = {}
    for name, df in outputs.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(
            path,
            sep=cfg.CSV_DELIMITER,
            encoding=cfg.CSV_ENCODING,
            index=False,
            lineterminator="\n",
        )
        meta["outputs_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()

    (destination / cfg.SPLIT_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return meta


if __name__ == "__main__":
    result = run(cfg.DATASET, cfg.ROOT)
    print(f"Полных пар: {result['full_pairs']}, повторов: {result['duplicates']}")
    for name in ("prepared", "train", "test"):
        print(f"{name}: {result['distributions'][name]['rows']}")
    print(f"catalog: {result['catalog_size']}")
