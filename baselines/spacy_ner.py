"""基线 3：现成工业级 NER 工具（spaCy 中文模型 zh_core_web_sm，基于 OntoNotes 5.0 预训练）。"""

from __future__ import annotations

import argparse

import spacy

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions


def build_label_map_for_dataset(entity_types: list[str]) -> dict[str, str]:
    """将 spaCy OntoNotes 标签公平映射到目标数据集标签体系。"""
    per_label = "PER" if "PER" in entity_types else ("NAME" if "NAME" in entity_types else "PER")
    gpe_label = "GPE" if "GPE" in entity_types else "LOC"
    return {
        "PERSON": per_label,
        "ORG": "ORG",
        "LOC": "LOC",
        "GPE": gpe_label,
    }


def predict_batch_spacy(
    nlp: spacy.Language,
    sentences: list[list[str]],
    label_map: dict[str, str],
    batch_size: int = 64,
) -> list[list[str]]:
    texts = ["".join(toks) for toks in sentences]
    preds: list[list[str]] = []
    for tokens, doc in zip(sentences, nlp.pipe(texts, batch_size=batch_size)):
        n = len(tokens)
        tags = ["O"] * n
        for ent in doc.ents:
            mapped = label_map.get(ent.label_)
            if not mapped:
                continue
            start = ent.start_char
            end = ent.end_char
            if start < 0 or end > n or start >= end:
                continue
            # 防止异常重叠覆盖已有实体
            if any(tags[pos] != "O" for pos in range(start, end)):
                continue
            tags[start] = f"B-{mapped}"
            for pos in range(start + 1, end):
                tags[pos] = f"I-{mapped}"
        preds.append(tags)
    return preds


def run_dataset(nlp: spacy.Language, dataset: str, model_pkg: str) -> None:
    ds_info, splits = load_dataset_splits(dataset)
    test_sents, test_tags = splits["test"]
    label_map = build_label_map_for_dataset(ds_info["entity_types"])

    def _predict_all(sents: list[list[str]]) -> list[list[str]]:
        return predict_batch_spacy(nlp, sents, label_map=label_map)

    preds, infer_sec = measure_inference(_predict_all, test_sents, warmup_count=16)
    pred_path, _ = save_prediction_and_meta(
        dataset=dataset,
        model_name="spacy_zh",
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=0.0,
        infer_seconds=infer_sec,
        extra_meta={"spacy_model": model_pkg, "label_map": label_map},
    )
    res = evaluate_predictions(test_tags, preds, model_name="spacy_zh")
    es = res["entity_strict"]
    print(
        f"[spacy_zh     | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"非法BIO={res['illegal_bio_transitions']}  infer={infer_sec:.2f}s  -> {pred_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 3：spaCy 中文 NER 模型")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    parser.add_argument(
        "--model",
        default="zh_core_web_sm",
        help="spaCy 中文模型包名",
    )
    args = parser.parse_args()

    # 仅保留 tok2vec 与 ner，关闭句法分析等无关组件以准确测量 NER 推理速度
    nlp = spacy.load(args.model, disable=["tagger", "parser", "attribute_ruler"])
    for ds in args.datasets:
        run_dataset(nlp, dataset=ds, model_pkg=args.model)


if __name__ == "__main__":
    main()
