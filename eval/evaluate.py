"""统一 NER 评测脚本：计算实体级严格指标、各类别指标与字级对照指标。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from sklearn.metrics import accuracy_score, f1_score as sk_f1_score

from eval.io_utils import (
    display_entity_type,
    display_model_name,
    extract_strict_bio_entities,
    find_illegal_bio_transitions,
    load_config,
    load_runtime_meta,
    parse_model_name_from_path,
    read_pred_file,
    remap_and_filter_tags,
    resolve_path,
)


def parse_align_args(items: list[str] | None) -> dict[str, str]:
    """解析形如 ['NAME:PER', 'GPE:LOC'] 的类别映射参数。"""
    align_map: dict[str, str] = {}
    if not items:
        return align_map
    for item in items:
        if ":" not in item:
            raise ValueError(f"类别映射格式错误：{item!r}，应为 原类别:目标类别")
        src, dst = item.split(":", 1)
        src, dst = src.strip(), dst.strip()
        if not src or not dst:
            raise ValueError(f"类别映射不能为空：{item!r}")
        align_map[src] = dst
    return align_map


def evaluate_predictions(
    golds: list[list[str]],
    preds: list[list[str]],
    model_name: str,
    align_map: dict[str, str] | None = None,
    allowed_types: set[str] | None = None,
    runtime_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对单个模型的预测序列计算实体级与字级评测指标。"""
    norm_golds = remap_and_filter_tags(golds, align_map=align_map, allowed_types=allowed_types)
    norm_preds = remap_and_filter_tags(preds, align_map=align_map, allowed_types=allowed_types)

    entity_p = float(
        precision_score(norm_golds, norm_preds, mode="strict", scheme=IOB2, zero_division=0)
    )
    entity_r = float(
        recall_score(norm_golds, norm_preds, mode="strict", scheme=IOB2, zero_division=0)
    )
    entity_micro_f1 = float(
        f1_score(
            norm_golds,
            norm_preds,
            average="micro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    entity_macro_f1 = float(
        f1_score(
            norm_golds,
            norm_preds,
            average="macro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    entity_weighted_f1 = float(
        f1_score(
            norm_golds,
            norm_preds,
            average="weighted",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )

    raw_report = classification_report(
        norm_golds,
        norm_preds,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
        zero_division=0,
    )
    per_type: dict[str, dict[str, float | int]] = {}
    if isinstance(raw_report, dict):
        skip_keys = {"micro avg", "macro avg", "weighted avg"}
        for key, stats in raw_report.items():
            if key in skip_keys or not isinstance(stats, dict):
                continue
            per_type[key] = {
                "precision": round(float(stats.get("precision", 0.0)), 6),
                "recall": round(float(stats.get("recall", 0.0)), 6),
                "f1": round(float(stats.get("f1-score", 0.0)), 6),
                "support": int(stats.get("support", 0)),
            }

    flat_golds = [tag for seq in norm_golds for tag in seq]
    flat_preds = [tag for seq in norm_preds for tag in seq]
    total_tokens = len(flat_golds)
    o_tokens = sum(1 for tag in flat_golds if tag == "O")
    o_ratio = o_tokens / total_tokens if total_tokens else 0.0

    token_acc = float(accuracy_score(flat_golds, flat_preds))
    non_o_labels = sorted({tag for tag in flat_golds + flat_preds if tag != "O"})
    if non_o_labels:
        token_non_o_micro_f1 = float(
            sk_f1_score(
                flat_golds,
                flat_preds,
                labels=non_o_labels,
                average="micro",
                zero_division=0,
            )
        )
        token_non_o_macro_f1 = float(
            sk_f1_score(
                flat_golds,
                flat_preds,
                labels=non_o_labels,
                average="macro",
                zero_division=0,
            )
        )
    else:
        token_non_o_micro_f1 = 0.0
        token_non_o_macro_f1 = 0.0

    gold_entity_count = sum(len(extract_strict_bio_entities(seq)) for seq in norm_golds)
    pred_entity_count = sum(len(extract_strict_bio_entities(seq)) for seq in norm_preds)
    illegal_bio_count = sum(len(find_illegal_bio_transitions(seq)) for seq in norm_preds)

    return {
        "model": model_name,
        "sentences": len(norm_golds),
        "tokens": total_tokens,
        "o_ratio": round(o_ratio, 6),
        "gold_entities": gold_entity_count,
        "pred_entities": pred_entity_count,
        "illegal_bio_transitions": illegal_bio_count,
        "entity_strict": {
            "precision": round(entity_p, 6),
            "recall": round(entity_r, 6),
            "micro_f1": round(entity_micro_f1, 6),
            "macro_f1": round(entity_macro_f1, 6),
            "weighted_f1": round(entity_weighted_f1, 6),
            "per_type": per_type,
        },
        "token": {
            "accuracy": round(token_acc, 6),
            "non_o_micro_f1": round(token_non_o_micro_f1, 6),
            "non_o_macro_f1": round(token_non_o_macro_f1, 6),
        },
        "runtime": runtime_meta or {},
    }


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_runtime(meta: dict[str, Any], key: str, suffix: str = "s") -> str:
    val = meta.get(key)
    if val is None:
        return "-"
    return f"{float(val):.2f}{suffix}"


def format_summary_markdown(results: list[dict[str, Any]], title: str = "模型评测汇总") -> str:
    """生成可直接粘贴进报告或 PPT 的 Markdown 对比表，并附简明缩写说明。"""
    lines = [
        f"## {title}",
        "",
        "| 模型 | 精确率 P | 召回率 R | 微平均 Micro-F1 | 宏平均 Macro-F1 | 字级非O F1 | 字级准确率 | 非法BIO转移 | 训练耗时 | 推理速度 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in results:
        es = item["entity_strict"]
        tk = item["token"]
        rt = item.get("runtime", {})
        m_label = display_model_name(item["model"])
        lines.append(
            "| {model} | {p} | {r} | **{mf1}** | {maf1} | {tf1} | {acc} | {ill} | {tr} | {inf} |".format(
                model=m_label,
                p=_fmt_pct(es["precision"]),
                r=_fmt_pct(es["recall"]),
                mf1=_fmt_pct(es["micro_f1"]),
                maf1=_fmt_pct(es["macro_f1"]),
                tf1=_fmt_pct(tk["non_o_micro_f1"]),
                acc=_fmt_pct(tk["accuracy"]),
                ill=item["illegal_bio_transitions"],
                tr=_fmt_runtime(rt, "train_seconds", "s"),
                inf=_fmt_runtime(rt, "sentences_per_sec", " 句/s"),
            )
        )

    all_types = sorted(
        {etype for item in results for etype in item["entity_strict"]["per_type"].keys()}
    )
    if all_types:
        lines.extend(["", "### 各类别实体严格 F1 细分", ""])
        header = "| 模型 | " + " | ".join(display_entity_type(t) for t in all_types) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in all_types) + " |"
        lines.extend([header, sep])
        for item in results:
            per_type = item["entity_strict"]["per_type"]
            m_label = display_model_name(item["model"])
            cells = [
                _fmt_pct(float(per_type[etype]["f1"])) if etype in per_type else "-"
                for etype in all_types
            ]
            lines.append(f"| {m_label} | " + " | ".join(cells) + " |")

    if results:
        sample = results[0]
        lines.extend(
            [
                "",
                f"> 测试集统计：共 {sample['sentences']} 句、{sample['tokens']} 字、"
                f"{sample['gold_entities']} 个真实实体，非实体 `O` 占比 {_fmt_pct(sample['o_ratio'])}。",
                "> 指标速查：**精确率 P**=标出的实体中全对的比例；**召回率 R**=真实实体中被完整找出的比例；"
                "**微平均 Micro-F1**=所有实体汇总后的综合得分（主排名指标）；**宏平均 Macro-F1**=各类别 F1 算术平均；"
                "**非法 BIO 转移**=违反标注规则的标签衔接次数（如非实体 `O` 后直接接实体内部 `I`）。",
            ]
        )

    return "\n".join(lines) + "\n"


def save_results(
    results: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
    title: str,
) -> tuple[Path, Path, Path]:
    """同时保存 JSON 详细指标、CSV 汇总表和 Markdown 报告表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}_metrics.json"
    csv_path = out_dir / f"{prefix}_metrics.csv"
    md_path = out_dir / f"{prefix}_metrics.md"

    json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    fieldnames = [
        "model",
        "sentences",
        "tokens",
        "o_ratio",
        "gold_entities",
        "pred_entities",
        "illegal_bio_transitions",
        "entity_precision",
        "entity_recall",
        "entity_micro_f1",
        "entity_macro_f1",
        "entity_weighted_f1",
        "token_non_o_micro_f1",
        "token_non_o_macro_f1",
        "token_accuracy",
        "train_seconds",
        "sentences_per_sec",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            es = item["entity_strict"]
            tk = item["token"]
            rt = item.get("runtime", {})
            writer.writerow(
                {
                    "model": item["model"],
                    "sentences": item["sentences"],
                    "tokens": item["tokens"],
                    "o_ratio": item["o_ratio"],
                    "gold_entities": item["gold_entities"],
                    "pred_entities": item["pred_entities"],
                    "illegal_bio_transitions": item["illegal_bio_transitions"],
                    "entity_precision": es["precision"],
                    "entity_recall": es["recall"],
                    "entity_micro_f1": es["micro_f1"],
                    "entity_macro_f1": es["macro_f1"],
                    "entity_weighted_f1": es["weighted_f1"],
                    "token_non_o_micro_f1": tk["non_o_micro_f1"],
                    "token_non_o_macro_f1": tk["non_o_macro_f1"],
                    "token_accuracy": tk["accuracy"],
                    "train_seconds": rt.get("train_seconds", ""),
                    "sentences_per_sec": rt.get("sentences_per_sec", ""),
                }
            )

    md_content = format_summary_markdown(results, title=title)
    md_path.write_text(md_content, encoding="utf-8", newline="\n")
    return json_path, csv_path, md_path


def collect_pred_files(
    pred_files: list[str] | None,
    pred_dir: str | None,
    dataset: str | None,
) -> list[Path]:
    """根据命令行参数收集待评测的预测文件列表。"""
    if pred_files:
        paths = [Path(p) for p in pred_files]
    else:
        config = load_config()
        target_dir = (
            Path(pred_dir)
            if pred_dir
            else resolve_path(config["paths"]["predictions_dir"])
        )
        pattern = f"{dataset}_*.pred.txt" if dataset else "*.pred.txt"
        paths = sorted(target_dir.glob(pattern))

    if not paths:
        raise FileNotFoundError("未找到任何待评测的 .pred.txt 文件")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"预测文件不存在：{p}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="统一计算 NER 模型实体级与字级评测指标")
    parser.add_argument(
        "--pred",
        nargs="+",
        help="一个或多个 .pred.txt 预测文件路径",
    )
    parser.add_argument(
        "--pred-dir",
        help="预测文件所在目录，默认读取 config.json 中的 outputs/predictions",
    )
    parser.add_argument(
        "--dataset",
        help="数据集标识，如 msra / resume / weibo，用于筛选文件与命名输出",
    )
    parser.add_argument(
        "--only-types",
        nargs="+",
        help="仅评测指定实体类别，例如 --only-types PER LOC ORG",
    )
    parser.add_argument(
        "--align",
        nargs="+",
        help="类别名称对齐映射，例如 --align NAME:PER",
    )
    parser.add_argument(
        "--out-dir",
        help="评测结果导出目录，默认读取 config.json 中的 outputs/metrics",
    )
    parser.add_argument(
        "--save-prefix",
        help="导出文件名前缀；指定后会写入 JSON、CSV 与 Markdown 汇总文件",
    )
    args = parser.parse_args()

    align_map = parse_align_args(args.align)
    allowed_types = set(args.only_types) if args.only_types else None
    pred_paths = collect_pred_files(args.pred, args.pred_dir, args.dataset)

    results: list[dict[str, Any]] = []
    ref_tokens: list[list[str]] | None = None
    ref_golds: list[list[str]] | None = None

    for pred_path in pred_paths:
        sentences, golds, preds = read_pred_file(pred_path)
        if ref_tokens is None:
            ref_tokens = sentences
            ref_golds = golds
        else:
            if sentences != ref_tokens or golds != ref_golds:
                raise ValueError(
                    f"预测文件 {pred_path} 的原句或真实标签与首个文件不一致，无法合并对比"
                )
        model_name = parse_model_name_from_path(pred_path, dataset=args.dataset)
        meta = load_runtime_meta(pred_path)
        results.append(
            evaluate_predictions(
                golds=golds,
                preds=preds,
                model_name=model_name,
                align_map=align_map,
                allowed_types=allowed_types,
                runtime_meta=meta,
            )
        )

    results.sort(key=lambda x: x["entity_strict"]["micro_f1"], reverse=True)
    title = f"{args.dataset} 数据集评测汇总" if args.dataset else "NER 模型评测汇总"
    md_text = format_summary_markdown(results, title=title)
    print(md_text)

    if args.save_prefix:
        config = load_config()
        out_dir = (
            Path(args.out_dir)
            if args.out_dir
            else resolve_path(config["paths"]["metrics_dir"])
        )
        json_path, csv_path, md_path = save_results(
            results=results,
            out_dir=out_dir,
            prefix=args.save_prefix,
            title=title,
        )
        print(f"已导出评测结果：\n- {json_path}\n- {csv_path}\n- {md_path}")


if __name__ == "__main__":
    main()
