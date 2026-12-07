"""基线 2：jieba 词性标注映射（nr -> 人名，ns -> 地名，nt -> 机构名）。"""

from __future__ import annotations

import argparse
import logging
import warnings

import jieba
import jieba.posseg as pseg

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions

jieba.setLogLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=SyntaxWarning, module="jieba")

DEFAULT_POS_MAP = {
    "nr": "PER",
    "ns": "LOC",
    "nt": "ORG",
}


def build_pos_map_for_dataset(entity_types: list[str]) -> dict[str, str]:
    """按目标数据集实际标签名对齐 nr/ns/nt（如 Resume 人名为 NAME）。"""
    pos_map = dict(DEFAULT_POS_MAP)
    if "PER" not in entity_types and "NAME" in entity_types:
        pos_map["nr"] = "NAME"
    return pos_map


def predict_sentence_jieba(tokens: list[str], pos_map: dict[str, str]) -> list[str]:
    text = "".join(tokens)
    tags: list[str] = []
    for pair in pseg.cut(text):
        word = pair.word
        flag = pair.flag
        if not word:
            continue
        etype = pos_map.get(flag)
        if etype:
            tags.append(f"B-{etype}")
            tags.extend(f"I-{etype}" for _ in range(len(word) - 1))
        else:
            tags.extend("O" for _ in range(len(word)))

    if len(tags) != len(tokens):
        raise ValueError(f"jieba 输出长度与原句不一致：{len(tags)} != {len(tokens)} -> {text!r}")
    return tags


def run_dataset(dataset: str) -> None:
    ds_info, splits = load_dataset_splits(dataset)
    test_sents, test_tags = splits["test"]
    pos_map = build_pos_map_for_dataset(ds_info["entity_types"])

    # 预先触发一次词典加载，排除加载开销进入推理计时
    _ = list(pseg.cut("北京大学"))

    def _predict_all(sents: list[list[str]]) -> list[list[str]]:
        return [predict_sentence_jieba(toks, pos_map) for toks in sents]

    preds, infer_sec = measure_inference(_predict_all, test_sents, warmup_count=10)
    pred_path, _ = save_prediction_and_meta(
        dataset=dataset,
        model_name="jieba_posseg",
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=0.0,
        infer_seconds=infer_sec,
        extra_meta={"pos_map": pos_map},
    )
    res = evaluate_predictions(test_tags, preds, model_name="jieba_posseg")
    es = res["entity_strict"]
    print(
        f"[jieba_posseg | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"infer={infer_sec:.2f}s  -> {pred_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 2：jieba 词性映射")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    args = parser.parse_args()
    for ds in args.datasets:
        run_dataset(ds)


if __name__ == "__main__":
    main()
