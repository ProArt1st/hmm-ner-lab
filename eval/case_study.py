"""自动案例分析脚本：筛选 HMM+维特比分对而基线模型分错的典型句子。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from eval.evaluate import parse_align_args
from eval.io_utils import (
    display_entity_type,
    display_model_name,
    extract_strict_bio_entities,
    find_illegal_bio_transitions,
    load_config,
    parse_model_name_from_path,
    read_pred_file,
    remap_and_filter_tags,
    resolve_path,
)

EntitySpan = tuple[str, int, int]


def _spans_overlap(a: EntitySpan, b: EntitySpan) -> bool:
    return max(a[1], b[1]) < min(a[2], b[2])


def _sentence_f1(gold: set[EntitySpan], pred: set[EntitySpan]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    tp = len(gold & pred)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    return 2 * p * r / (p + r)


def _format_entity(tokens: list[str], span: EntitySpan) -> str:
    etype, start, end = span
    text = "".join(tokens[start:end])
    return f"{text}【{display_entity_type(etype)}, 字位 {start}-{end}】"


def classify_baseline_errors(
    gold_entities: list[EntitySpan],
    base_entities: list[EntitySpan],
    base_illegal_transitions: list[tuple[int, str, str]],
    target_illegal_transitions: list[tuple[int, str, str]],
) -> list[str]:
    """归纳基线模型在单句上出现的错误类型。"""
    error_tags: list[str] = []
    gold_set = set(gold_entities)
    base_set = set(base_entities)

    if base_illegal_transitions and not target_illegal_transitions:
        error_tags.append("非法BIO转移")

    for g_ent in gold_entities:
        if g_ent in base_set:
            continue
        same_span_diff_type = [
            b for b in base_entities if b[1] == g_ent[1] and b[2] == g_ent[2] and b[0] != g_ent[0]
        ]
        if same_span_diff_type:
            error_tags.append("类别误判")
            continue

        overlapping = [b for b in base_entities if _spans_overlap(g_ent, b)]
        if overlapping:
            if any(b[0] == g_ent[0] for b in overlapping):
                error_tags.append("边界切错")
            else:
                error_tags.append("边界与类别均错")
        else:
            error_tags.append("漏召回")

    for b_ent in base_entities:
        if b_ent in gold_set:
            continue
        if not any(_spans_overlap(b_ent, g) for g in gold_entities):
            error_tags.append("误报实体")

    # 去重并保持顺序
    return list(dict.fromkeys(error_tags))


def find_win_cases(
    sentences: list[list[str]],
    golds: list[list[str]],
    target_preds: list[list[str]],
    baseline_preds: list[list[str]],
    include_relative: bool = True,
    align_map: dict[str, str] | None = None,
    allowed_types: set[str] | None = None,
) -> list[dict[str, Any]]:
    """筛选目标模型优于基线模型的句子，并附带详细差异与错误归类。"""
    norm_golds = remap_and_filter_tags(golds, align_map=align_map, allowed_types=allowed_types)
    norm_target = remap_and_filter_tags(
        target_preds, align_map=align_map, allowed_types=allowed_types
    )
    norm_base = remap_and_filter_tags(
        baseline_preds, align_map=align_map, allowed_types=allowed_types
    )

    cases: list[dict[str, Any]] = []
    for idx, (tokens, g_seq, t_seq, b_seq) in enumerate(
        zip(sentences, norm_golds, norm_target, norm_base)
    ):
        g_ents = extract_strict_bio_entities(g_seq)
        t_ents = extract_strict_bio_entities(t_seq)
        b_ents = extract_strict_bio_entities(b_seq)

        g_set, t_set, b_set = set(g_ents), set(t_ents), set(b_ents)
        t_f1 = _sentence_f1(g_set, t_set)
        b_f1 = _sentence_f1(g_set, b_set)

        t_illegal = find_illegal_bio_transitions(t_seq)
        b_illegal = find_illegal_bio_transitions(b_seq)

        is_perfect_win = bool(g_ents) and (t_set == g_set) and (b_set != g_set)
        is_relative_win = include_relative and (t_f1 > b_f1)

        if not (is_perfect_win or is_relative_win):
            continue

        error_types = classify_baseline_errors(g_ents, b_ents, b_illegal, t_illegal)
        cases.append(
            {
                "sentence_index": idx,
                "win_type": "perfect_win" if is_perfect_win else "relative_win",
                "sentence": "".join(tokens),
                "length": len(tokens),
                "target_f1": round(t_f1, 4),
                "baseline_f1": round(b_f1, 4),
                "f1_gap": round(t_f1 - b_f1, 4),
                "error_types": error_types,
                "gold_entities": [_format_entity(tokens, e) for e in g_ents],
                "target_entities": [_format_entity(tokens, e) for e in t_ents],
                "baseline_entities": [_format_entity(tokens, e) for e in b_ents],
                "baseline_illegal_transitions": [
                    {
                        "index": pos,
                        "char": tokens[pos],
                        "prev_tag": prev_t,
                        "curr_tag": curr_t,
                    }
                    for pos, prev_t, curr_t in b_illegal
                ],
            }
        )

    # 优先展示完全分对、F1 差距大且长度适中易读的句子
    cases.sort(
        key=lambda c: (
            0 if c["win_type"] == "perfect_win" else 1,
            -c["f1_gap"],
            abs(c["length"] - 24),
        )
    )
    return cases


def format_case_study_markdown(
    cases: list[dict[str, Any]],
    target_name: str,
    baseline_name: str,
    top_k: int = 15,
) -> str:
    """将筛选出的案例渲染为便于直接写进报告的 Markdown 文档。"""
    t_label = display_model_name(target_name)
    b_label = display_model_name(baseline_name)
    perfect_count = sum(1 for c in cases if c["win_type"] == "perfect_win")
    err_counter: Counter[str] = Counter()
    for c in cases:
        err_counter.update(c["error_types"])

    lines = [
        f"# 案例分析：{t_label} 优于 {b_label}",
        "",
        f"- 共筛选出有效优势句 **{len(cases)}** 条，其中「{t_label}」完全正确且「{b_label}」出错的句子 **{perfect_count}** 条。",
    ]

    if err_counter:
        dist = "、".join(f"{k} {v} 次" for k, v in err_counter.most_common())
        lines.append(f"- 对比模型错误类型分布：{dist}。")

    lines.append("")

    if not cases:
        lines.append("当前测试集未筛选出满足条件的优势案例。")
        return "\n".join(lines) + "\n"

    shown = cases[:top_k]
    lines.append(f"## 精选案例（前 {len(shown)} 条）")
    lines.append("")

    for rank, item in enumerate(shown, start=1):
        win_label = "目标完全正确" if item["win_type"] == "perfect_win" else "目标句级 F1 更高"
        err_desc = " / ".join(item["error_types"]) if item["error_types"] else "其他差异"
        lines.extend(
            [
                f"### 案例 {rank}（句号 #{item['sentence_index']} · {win_label} · {err_desc}）",
                "",
                f"- **原句**：{item['sentence']}",
                f"- **真实标注**：{'，'.join(item['gold_entities']) or '无'}",
                f"- **{t_label} 预测**：{'，'.join(item['target_entities']) or '无'}（句级 F1: {item['target_f1']:.2%}）",
                f"- **{b_label} 预测**：{'，'.join(item['baseline_entities']) or '无'}（句级 F1: {item['baseline_f1']:.2%}）",
            ]
        )
        if item["baseline_illegal_transitions"]:
            ill_desc = "；".join(
                f"第 {x['index']} 字「{x['char']}」发生 `{x['prev_tag']} -> {x['curr_tag']}`"
                for x in item["baseline_illegal_transitions"]
            )
            lines.append(f"- **对比模型非法 BIO 转移**：{ill_desc}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="自动筛选目标模型优于基线模型的 NER 案例")
    parser.add_argument("--target", required=True, help="目标模型预测文件，通常为 HMM+维特比")
    parser.add_argument("--baseline", required=True, help="待对比基线模型的预测文件")
    parser.add_argument("--dataset", help="数据集标识，用于解析模型名和命名导出文件")
    parser.add_argument("--top-k", type=int, default=15, help="Markdown 报告中展示的精选案例数")
    parser.add_argument(
        "--perfect-only",
        action="store_true",
        help="仅保留目标模型实体完全正确且基线出错的句子",
    )
    parser.add_argument("--only-types", nargs="+", help="仅对比指定实体类别")
    parser.add_argument("--align", nargs="+", help="类别映射，例如 NAME:PER")
    parser.add_argument("--out-dir", help="导出目录，默认读取 config.json 中的 outputs/metrics")
    parser.add_argument("--save-prefix", help="导出文件前缀；指定后输出 .md 与 .json")
    args = parser.parse_args()

    target_path = Path(args.target)
    baseline_path = Path(args.baseline)
    t_sents, t_golds, t_preds = read_pred_file(target_path)
    b_sents, b_golds, b_preds = read_pred_file(baseline_path)

    if t_sents != b_sents or t_golds != b_golds:
        raise ValueError("两个预测文件的原句或真实标签不一致，无法进行逐句对比")

    align_map = parse_align_args(args.align)
    allowed_types = set(args.only_types) if args.only_types else None

    target_name = parse_model_name_from_path(target_path, dataset=args.dataset)
    baseline_name = parse_model_name_from_path(baseline_path, dataset=args.dataset)

    cases = find_win_cases(
        sentences=t_sents,
        golds=t_golds,
        target_preds=t_preds,
        baseline_preds=b_preds,
        include_relative=not args.perfect_only,
        align_map=align_map,
        allowed_types=allowed_types,
    )

    md_text = format_case_study_markdown(
        cases=cases,
        target_name=target_name,
        baseline_name=baseline_name,
        top_k=args.top_k,
    )
    print(md_text)

    if args.save_prefix:
        config = load_config()
        out_dir = (
            Path(args.out_dir)
            if args.out_dir
            else resolve_path(config["paths"]["metrics_dir"])
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        md_path = out_dir / f"{args.save_prefix}.md"
        json_path = out_dir / f"{args.save_prefix}.json"
        md_path.write_text(md_text, encoding="utf-8", newline="\n")
        json_path.write_text(
            json.dumps(cases, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        print(f"已导出案例分析：\n- {md_path}\n- {json_path}")


if __name__ == "__main__":
    main()
