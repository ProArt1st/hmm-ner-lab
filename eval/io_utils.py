"""数据读写、格式校验、标签对齐与 BIO 实体解析工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "unigram_vote": "单字发射投票",
    "hmm_base": "HMM 基础版",
    "hmm_opt": "HMM 优化版",
    "hmm_viterbi": "HMM + 维特比",
    "jieba_posseg": "jieba 词性映射",
    "spacy_zh": "spaCy 中文模型",
    "crf": "条件随机场 CRF",
    "bilstm_crf": "BiLSTM-CRF",
    "roberta_zh": "RoBERTa 微调",
}

ENTITY_TYPE_ZH: dict[str, str] = {
    "PER": "人名",
    "NAME": "姓名",
    "LOC": "地名",
    "ORG": "机构名",
    "GPE": "行政区",
    "CONT": "国籍",
    "EDU": "学历",
    "PRO": "专业",
    "RACE": "民族",
    "TITLE": "职位/职称",
}


def display_model_name(model_name: str) -> str:
    """将模型代码代号转为易读的中文展示名。"""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def display_entity_type(etype: str) -> str:
    """为实体英文缩写补充中文含义，如 CONT -> 国籍(CONT)。"""
    zh = ENTITY_TYPE_ZH.get(etype)
    return f"{zh}({etype})" if zh else etype


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """读取项目根目录的公共配置。"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path_value: str | Path) -> Path:
    """将相对路径解析为基于项目根目录的绝对路径。"""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def read_bio_file(path: Path) -> tuple[list[list[str]], list[list[str]]]:
    """读取 2 列标准 BIO 数据集文件（字符\\tBIO标签，空行分句）。"""
    sentences: list[list[str]] = []
    tags: list[list[str]] = []
    cur_tokens: list[str] = []
    cur_tags: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                if cur_tokens:
                    sentences.append(cur_tokens)
                    tags.append(cur_tags)
                    cur_tokens = []
                    cur_tags = []
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(
                    f"{path} 第 {line_no} 行格式错误：期望 2 列制表符分隔，实际为 {len(parts)} 列 -> {line!r}"
                )
            token, tag = parts[0], parts[1].strip()
            if not tag:
                raise ValueError(f"{path} 第 {line_no} 行标签为空")
            cur_tokens.append(token)
            cur_tags.append(tag)

    if cur_tokens:
        sentences.append(cur_tokens)
        tags.append(cur_tags)

    if not sentences:
        raise ValueError(f"BIO 文件为空：{path}")
    return sentences, tags


def read_pred_file(
    path: Path,
) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    """读取 3 列统一预测文件（字符\\t真实标签\\t预测标签，空行分句）。"""
    sentences: list[list[str]] = []
    golds: list[list[str]] = []
    preds: list[list[str]] = []

    cur_tokens: list[str] = []
    cur_golds: list[str] = []
    cur_preds: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                if cur_tokens:
                    sentences.append(cur_tokens)
                    golds.append(cur_golds)
                    preds.append(cur_preds)
                    cur_tokens = []
                    cur_golds = []
                    cur_preds = []
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"{path} 第 {line_no} 行格式错误：期望 3 列制表符分隔，实际为 {len(parts)} 列 -> {line!r}"
                )
            token, gold_tag, pred_tag = parts[0], parts[1].strip(), parts[2].strip()
            if not gold_tag or not pred_tag:
                raise ValueError(f"{path} 第 {line_no} 行存在空标签")
            cur_tokens.append(token)
            cur_golds.append(gold_tag)
            cur_preds.append(pred_tag)

    if cur_tokens:
        sentences.append(cur_tokens)
        golds.append(cur_golds)
        preds.append(cur_preds)

    if not sentences:
        raise ValueError(f"预测文件为空：{path}")
    return sentences, golds, preds


def write_pred_file(
    path: Path,
    sentences: list[list[str]],
    golds: list[list[str]],
    preds: list[list[str]],
) -> None:
    """按全组约定写入 3 列预测文件（UTF-8，LF 换行）。"""
    if not (len(sentences) == len(golds) == len(preds)):
        raise ValueError(
            f"句子数量不一致：tokens={len(sentences)}, golds={len(golds)}, preds={len(preds)}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for sent_idx, (tokens, gold_seq, pred_seq) in enumerate(zip(sentences, golds, preds)):
        if not (len(tokens) == len(gold_seq) == len(pred_seq)):
            raise ValueError(
                f"第 {sent_idx} 句长度不一致：tokens={len(tokens)}, golds={len(gold_seq)}, preds={len(pred_seq)}"
            )
        for token, gold_tag, pred_tag in zip(tokens, gold_seq, pred_seq):
            lines.append(f"{token}\t{gold_tag}\t{pred_tag}")
        lines.append("")

    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8", newline="\n")


def parse_tag(tag: str) -> tuple[str, str]:
    """拆分单个 BIO 标签为 (前缀, 实体类别)。非实体 O 返回 ('O', '')。"""
    if tag == "O":
        return "O", ""
    if "-" not in tag:
        return tag, ""
    prefix, entity_type = tag.split("-", 1)
    return prefix, entity_type


def remap_and_filter_tags(
    tag_seqs: list[list[str]],
    align_map: dict[str, str] | None = None,
    allowed_types: set[str] | None = None,
) -> list[list[str]]:
    """按映射表对齐实体类别，并可选仅保留指定实体类别，其余置为 O。"""
    if not align_map and allowed_types is None:
        return [list(seq) for seq in tag_seqs]

    result: list[list[str]] = []
    for seq in tag_seqs:
        mapped_seq: list[str] = []
        for tag in seq:
            prefix, entity_type = parse_tag(tag)
            if prefix == "O" or not entity_type:
                mapped_seq.append("O")
                continue
            if align_map and entity_type in align_map:
                entity_type = align_map[entity_type]
            if allowed_types is not None and entity_type not in allowed_types:
                mapped_seq.append("O")
            else:
                mapped_seq.append(f"{prefix}-{entity_type}")
        result.append(mapped_seq)
    return result


def find_illegal_bio_transitions(tags: list[str]) -> list[tuple[int, str, str]]:
    """检测单个标签序列中的非法 BIO 转移，返回 (位置索引, 前一标签, 当前标签)。"""
    illegal: list[tuple[int, str, str]] = []
    prev_tag = "<START>"
    prev_prefix = "<START>"
    prev_type = ""

    for idx, tag in enumerate(tags):
        prefix, entity_type = parse_tag(tag)
        if prefix == "I":
            if prev_prefix not in ("B", "I") or prev_type != entity_type:
                illegal.append((idx, prev_tag, tag))
        prev_tag = tag
        prev_prefix = prefix
        prev_type = entity_type

    return illegal


def extract_strict_bio_entities(tags: list[str]) -> list[tuple[str, int, int]]:
    """按严格 IOB2 规则提取实体列表，元素为 (实体类型, 起始下标, 结束下标开区间)。"""
    entities: list[tuple[str, int, int]] = []
    cur_type: str | None = None
    cur_start: int = -1

    for idx, tag in enumerate(tags):
        prefix, entity_type = parse_tag(tag)
        if prefix == "B" and entity_type:
            if cur_type is not None:
                entities.append((cur_type, cur_start, idx))
            cur_type = entity_type
            cur_start = idx
        elif prefix == "I" and entity_type:
            if cur_type == entity_type:
                continue
            # 严格 IOB2 下，非法孤立 I-* 不构成合法续接，先闭合旧实体
            if cur_type is not None:
                entities.append((cur_type, cur_start, idx))
                cur_type = None
                cur_start = -1
        else:
            if cur_type is not None:
                entities.append((cur_type, cur_start, idx))
                cur_type = None
                cur_start = -1

    if cur_type is not None:
        entities.append((cur_type, cur_start, len(tags)))

    return entities


def parse_model_name_from_path(pred_path: Path, dataset: str | None = None) -> str:
    """从 <dataset>_<model>.pred.txt 文件名中提取模型名称。"""
    name = pred_path.name
    if name.endswith(".pred.txt"):
        stem = name[: -len(".pred.txt")]
    else:
        stem = pred_path.stem

    if dataset and stem.startswith(f"{dataset}_"):
        return stem[len(dataset) + 1 :]
    if "_" in stem:
        return stem.split("_", 1)[1]
    return stem


def load_runtime_meta(pred_path: Path) -> dict[str, Any] | None:
    """若预测文件同目录存在同名 .meta.json，则读取训练/推理耗时信息。"""
    name = pred_path.name
    if name.endswith(".pred.txt"):
        meta_name = name[: -len(".pred.txt")] + ".meta.json"
    else:
        meta_name = pred_path.stem + ".meta.json"
    meta_path = pred_path.parent / meta_name
    if not meta_path.exists():
        return None
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)
