import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg
from src.config import BASE, CATALOG, EPOCHS, OUTPUT, REVISION, ROOT, TEMPERATURE, TRAIN
from src.parser import parse


def read_csv(path):
    with path.open(encoding=cfg.CSV_ENCODING, newline="") as stream:
        return list(csv.DictReader(stream, delimiter=cfg.CSV_DELIMITER))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(texts, tokenizer, model):
    tokens = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    if tokens.input_ids.shape[1] > model.config.max_position_embeddings:
        raise ValueError("Полный текст превышает размер контекста RuBERT")
    cls = model(**tokens).last_hidden_state[:, 0]
    return F.normalize(cls, dim=1)


@torch.inference_mode()
def catalog_vectors(texts, tokenizer, model):
    model.eval()
    return np.concatenate(
        [
            encode(texts[i : i + cfg.BATCH_SIZE], tokenizer, model).numpy()
            for i in range(0, len(texts), cfg.BATCH_SIZE)
        ]
    )


def training_batches(rows, rng):
    """Запрос участвует раз за эпоху со всеми ответами и похожими соседями."""

    groups = defaultdict(list)
    queries = {}
    for row in rows:
        key = row["query_key"]
        queries.setdefault(key, row["query"])
        groups[key].append(row["replacement"])

    by_size = defaultdict(list)

    for key, text in queries.items():
        product = parse(text)
        bucket = (product.family, product.size) if product else None
        by_size[bucket].append(key)

    buckets = list(by_size.values())
    rng.shuffle(buckets)
    order = []

    for keys in buckets:
        rng.shuffle(keys)
        order.extend(keys)

    for start in range(0, len(order), cfg.BATCH_SIZE):
        keys = order[start : start + cfg.BATCH_SIZE]
        answers = list(dict.fromkeys(a for key in keys for a in groups[key]))
        target = torch.tensor(
            [[a in groups[key] for a in answers] for key in keys], dtype=torch.float32
        )
        yield [queries[k] for k in keys], answers, target / target.sum(
            dim=1, keepdim=True
        )


def fit_encoder(train, tokenizer, model):
    # Дообучаем слои контекстного кодирования, сохраняя исходные векторы слов.
    model.get_input_embeddings().requires_grad_(not cfg.FREEZE_WORD_EMBEDDINGS)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=cfg.LEARNING_RATE
    )
    rng = random.Random(cfg.TRAIN_SEED)
    losses = []

    for epoch in range(EPOCHS):
        total_loss = 0.0
        count = 0
        for texts, answers, target in training_batches(train, rng):
            queries = encode(texts, tokenizer, model)
            candidates = encode(answers, tokenizer, model)
            logits = queries @ candidates.T / TEMPERATURE
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
            optimizer.step()
            total_loss += loss.item() * len(texts)
            count += len(texts)
        losses.append(total_loss / count)
        print(
            f"Эпоха {epoch + 1}/{EPOCHS}, средняя потеря {losses[-1]:.4f}", flush=True
        )

    return losses


def load_base():
    cache = cfg.MODEL_CACHE / REVISION
    source = cache if (cache / "tokenizer_config.json").is_file() else BASE
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = AutoModel.from_pretrained(
        source, revision=REVISION, use_safetensors=True, add_pooling_layer=False
    )
    return tokenizer, model


def train_models():
    frozen = json.loads((ROOT / cfg.SPLIT_FILE).read_text(encoding="utf-8"))
    for path in (TRAIN, CATALOG):
        if digest(path) != frozen["outputs_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"{path.name} отличается от зафиксированной выборки")
    train, catalog = read_csv(TRAIN), read_csv(CATALOG)
    texts = [r["replacement"] for r in catalog]
    torch.manual_seed(cfg.TRAIN_SEED)
    tokenizer, model = load_base()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    losses = fit_encoder(train, tokenizer, model)
    model.save_pretrained(OUTPUT / cfg.ENCODER_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT / cfg.ENCODER_DIR)
    np.save(OUTPUT / cfg.VECTORS_FILE, catalog_vectors(texts, tokenizer, model))
    meta = {
        "base_model": BASE,
        "revision": REVISION,
        "pooling": "CLS, L2",
        "seed": cfg.TRAIN_SEED,
        "batch_size": cfg.BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": cfg.LEARNING_RATE,
        "optimizer": "AdamW",
        "temperature": TEMPERATURE,
        "loss": "cross entropy with all correct answers per query",
        "sampling": "unique query keys grouped by family and size",
        "frozen_word_embeddings": cfg.FREEZE_WORD_EMBEDDINGS,
        "max_grad_norm": cfg.MAX_GRAD_NORM,
        "loss_by_epoch": losses,
        "train_sha256": digest(TRAIN),
        "catalog_sha256": digest(CATALOG),
        "versions": {
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "numpy",
            )
        },
    }
    (OUTPUT / cfg.TRAINING_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


class SearchIndex:
    """Поиск RuBERT по каталогу. Порядок оценок совпадает с catalog.csv."""

    def __init__(self):
        meta = json.loads((OUTPUT / cfg.TRAINING_FILE).read_text(encoding="utf-8"))
        self.catalog = read_csv(CATALOG)
        if digest(CATALOG) != meta["catalog_sha256"]:
            raise ValueError("Каталог изменился после обучения")
        self.tokenizer = AutoTokenizer.from_pretrained(
            OUTPUT / cfg.ENCODER_DIR, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            OUTPUT / cfg.ENCODER_DIR, local_files_only=True, add_pooling_layer=False
        ).eval()
        self.dense_vectors = np.load(OUTPUT / cfg.VECTORS_FILE)
        if len(self.catalog) != len(self.dense_vectors):
            raise ValueError("Число векторов отличается от размера каталога")

    @torch.inference_mode()
    def scores(self, query, positions):
        return (
            self.dense_vectors[positions]
            @ encode([query], self.tokenizer, self.model)[0].numpy()
        )


if __name__ == "__main__":
    torch.set_num_threads(min(cfg.MAX_CPU_THREADS, torch.get_num_threads()))
    train_models()
