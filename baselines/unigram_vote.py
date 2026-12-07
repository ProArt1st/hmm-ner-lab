"""基线 1：高频发射单字投票（无状态转移，作为 HMM 消融对照）。"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions


class UnigramVoteTagger:
    """统计训练集中每个字对应出现频次最高的 BIO 标签，未登录字默认标 O。"""

    def __init__(self) -> None:
        self.char_best_tag: dict[str, str] = {}

    def fit(self, sentences: list[list[str]], tag_seqs: list[list[str]]) -> None:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for tokens, tags in zip(sentences, tag_seqs):
            for ch, tag in zip(tokens, tags):
                counts[ch][tag] += 1

        self.char_best_tag = {}
        for ch, tag_counter in counts.items():
            # 频次相同时按字典序稳定打破平局，确保可复现
            best_tag = sorted(tag_counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            self.char_best_tag[ch] = best_tag

    def predict(self, sentences: list[list[str]]) -> list[list[str]]:
        return [
            [self.char_best_tag.get(ch, "O") for ch in tokens]
            for tokens in sentences
        ]


def run_dataset(dataset: str) -> None:
    _, splits = load_dataset_splits(dataset)
    train_sents, train_tags = splits["train"]
    test_sents, test_tags = splits["test"]

    model = UnigramVoteTagger()
    t0 = time.perf_counter()
    model.fit(train_sents, train_tags)
    train_sec = time.perf_counter() - t0

    preds, infer_sec = measure_inference(model.predict, test_sents)
    pred_path, _ = save_prediction_and_meta(
        dataset=dataset,
        model_name="unigram_vote",
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=train_sec,
        infer_seconds=infer_sec,
        extra_meta={"vocab_size": len(model.char_best_tag)},
    )
    res = evaluate_predictions(test_tags, preds, model_name="unigram_vote")
    es = res["entity_strict"]
    print(
        f"[unigram_vote | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"非法BIO={res['illegal_bio_transitions']:4d}  train={train_sec:.3f}s  -> {pred_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 1：高频发射单字投票")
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
