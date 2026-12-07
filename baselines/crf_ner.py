"""基线 4：条件随机场 CRF（sklearn-crfsuite，在验证集调正则系数后测测试集）。"""

from __future__ import annotations

import argparse
import time
import unicodedata
from typing import Any

import sklearn_crfsuite

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions


def _char_type(ch: str) -> str:
    if ch.isdigit():
        return "DIGIT"
    if ch.isascii() and ch.isalpha():
        return "ALPHA"
    cat = unicodedata.category(ch)
    if cat.startswith("P"):
        return "PUNCT"
    if "\u4e00" <= ch <= "\u9fff":
        return "CJK"
    return "OTHER"


def sent2features(tokens: list[str]) -> list[dict[str, Any]]:
    """提取标准字级窗口与二元组合特征模板。"""
    n = len(tokens)
    feats_list: list[dict[str, Any]] = []
    for i, ch in enumerate(tokens):
        feat: dict[str, Any] = {
            "bias": 1.0,
            "c0": ch,
            "t0": _char_type(ch),
        }
        if i > 0:
            prev1 = tokens[i - 1]
            feat["c-1"] = prev1
            feat["t-1"] = _char_type(prev1)
            feat["c-1:0"] = prev1 + ch
        else:
            feat["BOS"] = True

        if i > 1:
            prev2 = tokens[i - 2]
            feat["c-2"] = prev2
            feat["c-2:-1"] = prev2 + tokens[i - 1]

        if i < n - 1:
            next1 = tokens[i + 1]
            feat["c+1"] = next1
            feat["t+1"] = _char_type(next1)
            feat["c0:+1"] = ch + next1
        else:
            feat["EOS"] = True

        if i < n - 2:
            next2 = tokens[i + 2]
            feat["c+2"] = next2
            feat["c+1:+2"] = tokens[i + 1] + next2

        feats_list.append(feat)
    return feats_list


def train_and_eval_crf(
    x_train: list[list[dict[str, Any]]],
    y_train: list[list[str]],
    c1: float,
    c2: float,
    max_iterations: int,
) -> tuple[sklearn_crfsuite.CRF, float]:
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iterations,
        all_possible_transitions=True,
    )
    t0 = time.perf_counter()
    crf.fit(x_train, y_train)
    train_sec = time.perf_counter() - t0
    return crf, train_sec


def run_dataset(
    dataset: str,
    candidates: list[tuple[float, float]],
    max_iterations: int,
) -> None:
    _, splits = load_dataset_splits(dataset)
    train_sents, train_tags = splits["train"]
    dev_sents, dev_tags = splits["dev"]
    test_sents, test_tags = splits["test"]

    x_train = [sent2features(s) for s in train_sents]
    x_dev = [sent2features(s) for s in dev_sents]

    best_crf: sklearn_crfsuite.CRF | None = None
    best_params = candidates[0]
    best_dev_f1 = -1.0
    best_train_sec = 0.0

    for c1, c2 in candidates:
        crf, train_sec = train_and_eval_crf(x_train, train_tags, c1, c2, max_iterations)
        dev_preds = crf.predict(x_dev)
        dev_res = evaluate_predictions(dev_tags, dev_preds, model_name="crf_dev")
        dev_f1 = float(dev_res["entity_strict"]["micro_f1"])
        print(
            f"  [CRF dev | {dataset:6s}] c1={c1}, c2={c2} -> "
            f"dev Micro-F1={dev_f1*100:5.2f}% (train={train_sec:.2f}s)"
        )
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_crf = crf
            best_params = (c1, c2)
            best_train_sec = train_sec

    assert best_crf is not None

    def _predict_sentences(sents: list[list[str]]) -> list[list[str]]:
        feats = [sent2features(s) for s in sents]
        return best_crf.predict(feats)

    preds, infer_sec = measure_inference(_predict_sentences, test_sents, warmup_count=16)
    pred_path, _ = save_prediction_and_meta(
        dataset=dataset,
        model_name="crf",
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=best_train_sec,
        infer_seconds=infer_sec,
        extra_meta={
            "c1": best_params[0],
            "c2": best_params[1],
            "max_iterations": max_iterations,
            "best_dev_micro_f1": round(best_dev_f1, 6),
        },
    )
    res = evaluate_predictions(test_tags, preds, model_name="crf")
    es = res["entity_strict"]
    print(
        f"[crf          | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"(best c1={best_params[0]}, c2={best_params[1]}, dev={best_dev_f1*100:5.2f}%)  -> {pred_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 4：条件随机场 CRF")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="L-BFGS 最大迭代次数",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="跳过网格搜索，仅用默认 (0.1, 0.1) 快速训练",
    )
    args = parser.parse_args()

    candidates = [(0.1, 0.1)] if args.quick else [(0.05, 0.05), (0.1, 0.1), (0.2, 0.05)]
    for ds in args.datasets:
        run_dataset(ds, candidates=candidates, max_iterations=args.max_iter)


if __name__ == "__main__":
    main()
