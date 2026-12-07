"""基线模型公共读写、计时与元数据保存工具。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from eval.io_utils import load_config, read_bio_file, resolve_path, write_pred_file

DatasetSplits = dict[str, tuple[list[list[str]], list[list[str]]]]


def load_dataset_splits(dataset: str) -> tuple[dict[str, Any], DatasetSplits]:
    """按 config.json 加载指定数据集的 train / dev / test 划分。"""
    cfg = load_config()
    if dataset not in cfg["datasets"]:
        raise KeyError(f"未知数据集：{dataset}，可选：{list(cfg['datasets'].keys())}")

    ds_info = cfg["datasets"][dataset]
    ds_dir = resolve_path(ds_info["dir"])
    splits: DatasetSplits = {}
    for split_name, filename in ds_info["splits"].items():
        if not filename:
            continue
        split_path = ds_dir / filename
        splits[split_name] = read_bio_file(split_path)
    return ds_info, splits


def measure_inference(
    predict_fn: Callable[[list[list[str]]], list[list[str]]],
    sentences: list[list[str]],
    warmup_count: int = 16,
) -> tuple[list[list[str]], float]:
    """先预热少量句子，再统计完整测试集纯推理耗时（秒）。"""
    if warmup_count > 0 and sentences:
        _ = predict_fn(sentences[: min(warmup_count, len(sentences))])

    start = time.perf_counter()
    preds = predict_fn(sentences)
    elapsed = time.perf_counter() - start
    return preds, elapsed


def save_prediction_and_meta(
    dataset: str,
    model_name: str,
    sentences: list[list[str]],
    golds: list[list[str]],
    preds: list[list[str]],
    train_seconds: float,
    infer_seconds: float,
    device: str = "cpu",
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """统一写出 <dataset>_<model>.pred.txt 与对应 .meta.json。"""
    cfg = load_config()
    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{dataset}_{model_name}.pred.txt"
    meta_path = pred_dir / f"{dataset}_{model_name}.meta.json"

    write_pred_file(pred_path, sentences, golds, preds)

    sent_count = len(sentences)
    sps = sent_count / infer_seconds if infer_seconds > 0 else 0.0
    meta: dict[str, Any] = {
        "dataset": dataset,
        "model": model_name,
        "device": device,
        "test_sentences": sent_count,
        "train_seconds": round(train_seconds, 4),
        "infer_seconds": round(infer_seconds, 4),
        "sentences_per_sec": round(sps, 2),
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return pred_path, meta_path
