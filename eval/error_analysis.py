"""深度误差拆解、高清对比图绘制与综合 Case Study 汇总脚本。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.case_study import find_win_cases, format_case_study_markdown
from eval.evaluate import evaluate_predictions
from eval.io_utils import (
    extract_strict_bio_entities,
    load_config,
    load_runtime_meta,
    read_bio_file,
    read_pred_file,
    remap_and_filter_tags,
    resolve_path,
)

MODEL_ORDER = [
    "unigram_vote",
    "hmm_base",
    "jieba_posseg",
    "hmm_opt",
    "spacy_zh",
    "crf",
    "bilstm_crf",
    "roberta_zh",
]

MODEL_LABELS = {
    "unigram_vote": "单字投票",
    "hmm_base": "HMM 基础版",
    "jieba_posseg": "jieba 词性",
    "hmm_opt": "HMM 优化版",
    "spacy_zh": "spaCy 中文",
    "crf": "CRF",
    "bilstm_crf": "BiLSTM-CRF",
    "roberta_zh": "RoBERTa 微调",
}

DATASET_LABELS = {
    "msra": "MSRA 新闻",
    "resume": "Resume 简历",
    "weibo": "Weibo 微博",
}

ERROR_TYPES = ["漏召回", "边界切错", "类别误判", "边界与类别均错", "误报实体"]
LENGTH_BUCKETS = [("1-2字", 1, 2), ("3-5字", 3, 5), ("6字及以上", 6, 10**9)]


def setup_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.linewidth"] = 0.8


def _spans_overlap(a: tuple[str, int, int], b: tuple[str, int, int]) -> bool:
    return max(a[1], b[1]) < min(a[2], b[2])


def load_all_predictions(
    datasets: list[str],
    models: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """加载全部数据集的各模型预测序列与耗时元数据。"""
    cfg = load_config()
    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    data: dict[str, dict[str, dict[str, Any]]] = {}

    for ds in datasets:
        data[ds] = {}
        for m in models:
            pred_path = pred_dir / f"{ds}_{m}.pred.txt"
            if not pred_path.exists():
                continue
            sents, golds, preds = read_pred_file(pred_path)
            meta = load_runtime_meta(pred_path) or {}
            data[ds][m] = {
                "path": pred_path,
                "sentences": sents,
                "golds": golds,
                "preds": preds,
                "meta": meta,
            }
    return data


def compute_error_breakdown(
    golds: list[list[str]],
    preds: list[list[str]],
) -> dict[str, int]:
    """将全部非完全匹配的实体误差拆解为 5 类错误计数。"""
    counts: Counter[str] = Counter({k: 0 for k in ERROR_TYPES})
    for g_seq, p_seq in zip(golds, preds):
        g_ents = extract_strict_bio_entities(g_seq)
        p_ents = extract_strict_bio_entities(p_seq)
        g_set = set(g_ents)
        p_set = set(p_ents)

        for g in g_ents:
            if g in p_set:
                continue
            same_span_diff_type = [
                p for p in p_ents if p[1] == g[1] and p[2] == g[2] and p[0] != g[0]
            ]
            if same_span_diff_type:
                counts["类别误判"] += 1
                continue
            overlaps = [p for p in p_ents if _spans_overlap(g, p)]
            if overlaps:
                if any(p[0] == g[0] for p in overlaps):
                    counts["边界切错"] += 1
                else:
                    counts["边界与类别均错"] += 1
            else:
                counts["漏召回"] += 1

        for p in p_ents:
            if p in g_set:
                continue
            if not any(_spans_overlap(p, g) for g in g_ents):
                counts["误报实体"] += 1

    return {k: int(counts[k]) for k in ERROR_TYPES}


def compute_length_bucket_metrics(
    golds: list[list[str]],
    preds: list[list[str]],
) -> dict[str, dict[str, float | int]]:
    """按实体字符长度分层计算严格精确率、召回率与 F1。"""
    tp: Counter[str] = Counter()
    gold_cnt: Counter[str] = Counter()
    pred_cnt: Counter[str] = Counter()

    def _bucket(length: int) -> str:
        for name, lo, hi in LENGTH_BUCKETS:
            if lo <= length <= hi:
                return name
        return LENGTH_BUCKETS[-1][0]

    for g_seq, p_seq in zip(golds, preds):
        g_set = set(extract_strict_bio_entities(g_seq))
        p_set = set(extract_strict_bio_entities(p_seq))
        for ent in g_set:
            b = _bucket(ent[2] - ent[1])
            gold_cnt[b] += 1
            if ent in p_set:
                tp[b] += 1
        for ent in p_set:
            b = _bucket(ent[2] - ent[1])
            pred_cnt[b] += 1

    result: dict[str, dict[str, float | int]] = {}
    for name, _, _ in LENGTH_BUCKETS:
        g_n = gold_cnt[name]
        p_n = pred_cnt[name]
        t_n = tp[name]
        prec = t_n / p_n if p_n else 0.0
        rec = t_n / g_n if g_n else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        result[name] = {
            "gold": g_n,
            "pred": p_n,
            "tp": t_n,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }
    return result


def build_seen_entity_texts(dataset: str) -> set[str]:
    """收集训练集中出现过的全部实体文本字符串集合。"""
    cfg = load_config()
    ds_info = cfg["datasets"][dataset]
    train_path = resolve_path(ds_info["dir"]) / ds_info["splits"]["train"]
    train_sents, train_tags = read_bio_file(train_path)

    seen: set[str] = set()
    for tokens, tags in zip(train_sents, train_tags):
        for _, start, end in extract_strict_bio_entities(tags):
            seen.add("".join(tokens[start:end]))
    return seen


def compute_seen_unseen_recall(
    sentences: list[list[str]],
    golds: list[list[str]],
    preds: list[list[str]],
    seen_texts: set[str],
) -> dict[str, dict[str, float | int]]:
    """区分训练集已见实体（Seen）与未登录实体（Unseen）分别计算严格召回率。"""
    stats = {
        "seen": {"gold": 0, "tp": 0},
        "unseen": {"gold": 0, "tp": 0},
    }
    for tokens, g_seq, p_seq in zip(sentences, golds, preds):
        g_ents = extract_strict_bio_entities(g_seq)
        p_set = set(extract_strict_bio_entities(p_seq))
        for ent in g_ents:
            text = "".join(tokens[ent[1] : ent[2]])
            group = "seen" if text in seen_texts else "unseen"
            stats[group]["gold"] += 1
            if ent in p_set:
                stats[group]["tp"] += 1

    out: dict[str, dict[str, float | int]] = {}
    for group in ("seen", "unseen"):
        g_n = stats[group]["gold"]
        t_n = stats[group]["tp"]
        out[group] = {
            "gold": g_n,
            "tp": t_n,
            "recall": round(t_n / g_n if g_n else 0.0, 6),
        }
    return out


def plot_fig1_model_comparison(
    full_scores: dict[str, dict[str, float]],
    common_scores: dict[str, dict[str, float]],
    models: list[str],
    out_path: Path,
) -> None:
    """图 1：三数据集 8 模型实体 Micro-F1 分组柱状图（左：全类别，右：公共三类对齐）。"""
    datasets = ["msra", "resume", "weibo"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=220, sharey=True)
    x = np.arange(len(models))
    width = 0.25

    panels = [
        (axes[0], full_scores, "轨道 A：数据集全类别微平均 F1（%）"),
        (axes[1], common_scores, "轨道 B：人名/地名/机构名对齐子集微平均 F1（%）"),
    ]
    for ax, score_map, title in panels:
        for d_idx, ds in enumerate(datasets):
            vals = [score_map[ds].get(m, 0.0) * 100.0 for m in models]
            bars = ax.bar(
                x + (d_idx - 1) * width,
                vals,
                width=width,
                label=DATASET_LABELS[ds],
                color=colors[d_idx],
                edgecolor="white",
                linewidth=0.6,
            )
            for bar, val in zip(bars, vals):
                if val >= 5.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + 1.1,
                        f"{val:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        rotation=90,
                        color="#333333",
                    )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        # 淡淡高亮 HMM 基础版与优化版区域
        ax.axvspan(0.55, 1.45, color="#FFF3CD", alpha=0.35, zorder=0)
        ax.axvspan(2.55, 3.45, color="#D1ECF1", alpha=0.45, zorder=0)

    axes[0].set_ylabel("实体级严格微平均 F1（%）", fontsize=10.5)
    axes[1].legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle("多数据集 8 模型中文命名实体识别双轨对比（浅色底纹标出 HMM 基础版与优化版）", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig2_error_breakdown(
    error_data: dict[str, dict[str, dict[str, int]]],
    models: list[str],
    out_path: Path,
) -> None:
    """图 2：五类错误形态占比堆叠横向柱状图。"""
    datasets = ["msra", "resume", "weibo"]
    palette = {
        "漏召回": "#4C78A8",
        "边界切错": "#F58518",
        "类别误判": "#E45756",
        "边界与类别均错": "#B279A2",
        "误报实体": "#72B7B2",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), dpi=220, sharey=True)
    y = np.arange(len(models))

    for ax, ds in zip(axes, datasets):
        left = np.zeros(len(models), dtype=np.float64)
        totals = [
            max(sum(error_data[ds][m].values()), 1) for m in models
        ]
        for etype in ERROR_TYPES:
            pcts = np.array(
                [error_data[ds][m][etype] / tot * 100.0 for m, tot in zip(models, totals)],
                dtype=np.float64,
            )
            bars = ax.barh(
                y,
                pcts,
                left=left,
                height=0.62,
                label=etype,
                color=palette[etype],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, pct, l_val in zip(bars, pcts, left):
                if pct >= 11.0:
                    ax.text(
                        l_val + pct / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{pct:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white",
                        fontweight="bold",
                    )
            left += pcts

        for idx, m in enumerate(models):
            tot_err = sum(error_data[ds][m].values())
            ax.text(101.2, idx, f"n={tot_err}", va="center", ha="left", fontsize=7.8, color="#444444")

        ax.set_title(f"{DATASET_LABELS[ds]}", fontsize=11, fontweight="bold")
        ax.set_xlim(0, 122)
        ax.set_xlabel("各类错误占比（%）", fontsize=9.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODEL_LABELS[m] for m in models], fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.94), frameon=True, fontsize=9.5)
    fig.suptitle("各模型五类实体错误形态构成拆解（右侧 n 为该模型错例总数）", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_entity_length(
    length_data: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    out_path: Path,
) -> None:
    """图 3：按实体长度分层（1-2字 / 3-5字 / 6字及以上）的严格 F1 趋势折线图。"""
    datasets = ["msra", "resume", "weibo"]
    key_models = ["roberta_zh", "bilstm_crf", "crf", "hmm_opt", "hmm_base", "spacy_zh", "jieba_posseg"]
    styles = {
        "roberta_zh": ("#D62728", "o", "-"),
        "bilstm_crf": ("#9467BD", "s", "-"),
        "crf": ("#1F77B4", "^", "-"),
        "hmm_opt": ("#2CA02C", "D", "-"),
        "hmm_base": ("#FF7F0E", "v", "--"),
        "spacy_zh": ("#8C564B", "P", ":"),
        "jieba_posseg": ("#7F7F7F", "X", ":"),
    }
    bucket_names = [b[0] for b in LENGTH_BUCKETS]
    x = np.arange(len(bucket_names))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220, sharey=True)
    for ax, ds in zip(axes, datasets):
        for m in key_models:
            color, marker, ls = styles[m]
            vals = [float(length_data[ds][m][b]["f1"]) * 100.0 for b in bucket_names]
            lw = 2.4 if m in ("hmm_opt", "roberta_zh") else 1.7
            ax.plot(
                x,
                vals,
                label=MODEL_LABELS[m],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=6.2,
            )
        # 在横轴标签上标出每档真实实体数
        sample_m = key_models[0]
        xlabels = [
            f"{b}\n(n={length_data[ds][sample_m][b]['gold']})"
            for b in bucket_names
        ]
        ax.set_title(DATASET_LABELS[ds], fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[0].set_ylabel("分长度实体严格 F1（%）", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.93), frameon=True, fontsize=8.8)
    fig.suptitle("实体长度分层评测：对比长实体边界退化与细粒度标注（BMES）优化效果", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig4_seen_unseen(
    seen_data: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    models: list[str],
    out_path: Path,
) -> None:
    """图 4：已见实体（Seen）vs 未登录实体（Unseen / OOV）严格召回率对比图。"""
    datasets = ["msra", "resume", "weibo"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=220, sharey=True)
    x = np.arange(len(models))
    width = 0.36

    for ax, ds in zip(axes, datasets):
        seen_vals = [float(seen_data[ds][m]["seen"]["recall"]) * 100.0 for m in models]
        unseen_vals = [float(seen_data[ds][m]["unseen"]["recall"]) * 100.0 for m in models]
        s_cnt = seen_data[ds][models[0]]["seen"]["gold"]
        u_cnt = seen_data[ds][models[0]]["unseen"]["gold"]
        u_pct = u_cnt / max(s_cnt + u_cnt, 1) * 100.0

        b1 = ax.bar(x - width / 2, seen_vals, width, label="训练集已见实体", color="#4C78A8")
        b2 = ax.bar(x + width / 2, unseen_vals, width, label="未登录新实体", color="#E45756")

        for bar, val in zip(b1, seen_vals):
            if val >= 8:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.8)
        for bar, val in zip(b2, unseen_vals):
            if val >= 8:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.8)

        ax.set_title(f"{DATASET_LABELS[ds]}（未登录实体占 {u_pct:.1f}%）", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("实体严格召回率（%）", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.93), frameon=True, fontsize=9.5)
    fig.suptitle("训练集已见实体与未登录新实体（OOV）泛化能力对比", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig5_speed_accuracy(
    msra_eval: dict[str, dict[str, Any]],
    models: list[str],
    out_path: Path,
) -> None:
    """图 5：MSRA 精度–推理速度权衡散点图（横轴对数吞吐量，纵轴 Micro-F1）。"""
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=220)

    paradigm_colors = {
        "unigram_vote": "#7F7F7F",
        "hmm_base": "#FF7F0E",
        "hmm_opt": "#2CA02C",
        "jieba_posseg": "#17BECF",
        "spacy_zh": "#8C564B",
        "crf": "#1F77B4",
        "bilstm_crf": "#9467BD",
        "roberta_zh": "#D62728",
    }
    offsets = {
        "roberta_zh": (14, 2),
        "bilstm_crf": (-20, -34),
        "crf": (16, -6),
        "spacy_zh": (14, 6),
        "hmm_opt": (-128, 6),
        "jieba_posseg": (-120, -18),
        "hmm_base": (16, -14),
        "unigram_vote": (-128, 16),
    }

    for m in models:
        res = msra_eval[m]
        f1 = float(res["entity_strict"]["micro_f1"]) * 100.0
        rt = res.get("runtime", {})
        sps = float(rt.get("sentences_per_sec", 1.0))
        train_s = float(rt.get("train_seconds", 0.0))
        size = 190 if m in ("hmm_opt", "hmm_base", "roberta_zh") else 130
        edge = "#111111" if m in ("hmm_opt", "hmm_base") else "white"

        ax.scatter(
            sps,
            f1,
            s=size,
            color=paradigm_colors[m],
            edgecolors=edge,
            linewidths=1.4,
            zorder=4,
        )
        dx, dy = offsets.get(m, (8, 4))
        train_note = f"训练 {train_s:.1f}s" if train_s > 0 else "免训练"
        ax.annotate(
            f"{MODEL_LABELS[m]}\nF1={f1:.1f}% · {train_note}",
            xy=(sps, f1),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#DDDDDD", "alpha": 0.9},
            arrowprops={"arrowstyle": "-", "color": "#AAAAAA", "lw": 0.8},
        )

    ax.set_xscale("log")
    ax.set_xlim(300, 900000)
    ax.set_ylim(5, 105)
    ax.set_xlabel("测试集推理速度（句/秒，对数刻度，越靠右越快）", fontsize=10.5)
    ax.set_ylabel("MSRA 实体严格微平均 F1（%）", fontsize=10.5)
    ax.set_title("MSRA 新闻数据集：8 模型精度与推理速度权衡散点图", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_case_study_digest(
    pred_data: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    """生成覆盖 4 类胜出机理 + 1 类反例的综合 Case Study 文档。"""
    comparisons = [
        (
            "msra",
            "hmm_opt",
            "unigram_vote",
            "机理 1：维特比全局解码消除非法 BIO 转移（MSRA：HMM 优化版 vs 单字发射投票）",
            None,
            None,
            4,
        ),
        (
            "msra",
            "hmm_opt",
            "jieba_posseg",
            "机理 2：字级全局路径胜过分词粒度切碎边界（MSRA：HMM 优化版 vs jieba 词性映射）",
            None,
            None,
            4,
        ),
        (
            "resume",
            "hmm_opt",
            "spacy_zh",
            "机理 3：垂直领域有监督统计胜过工业通用工具（Resume 人名/地名/机构名子集：HMM 优化版 vs spaCy 中文模型）",
            {"NAME": "PER"},
            {"PER", "LOC", "ORG"},
            4,
        ),
        (
            "weibo",
            "hmm_opt",
            "bilstm_crf",
            "机理 4：小样本下统计模型稳健性胜过局部过拟合神经网络（Weibo：HMM 优化版 vs BiLSTM-CRF）",
            None,
            None,
            4,
        ),
        (
            "msra",
            "roberta_zh",
            "hmm_opt",
            "反例平衡视角：长距上下文与复杂机构名消歧（MSRA：RoBERTa 微调 优于 HMM 优化版）",
            None,
            None,
            3,
        ),
    ]

    sections = [
        "# 综合案例分析精选",
        "",
        "本文档由 `eval/error_analysis.py` 自动从三套真实测试集预测中挖掘生成，覆盖四类「HMM+维特比胜出」机理与一类「预训练模型胜出」反例，可直接用于课程报告第 4 章与答辩 PPT。",
        "",
        "> **名词速查**：**实体标注格式**如 `赵桂花【人名(PER), 字位 11-14】` 表示从第 11 个字到第 14 个字（不含第 14 字）的人名实体；**非法 BIO 转移**指违反逐字标注语法的衔接（如非实体 `O` 后直接出现实体内部 `I-*`）；**句级 F1** 为单句内预测实体与真实实体的严格匹配综合分。",
        "",
    ]

    for ds, target_m, base_m, heading, align_map, only_types, top_k in comparisons:
        t_obj = pred_data[ds][target_m]
        b_obj = pred_data[ds][base_m]
        cases = find_win_cases(
            sentences=t_obj["sentences"],
            golds=t_obj["golds"],
            target_preds=t_obj["preds"],
            baseline_preds=b_obj["preds"],
            include_relative=True,
            align_map=align_map,
            allowed_types=only_types,
        )
        body = format_case_study_markdown(
            cases=cases,
            target_name=target_m,
            baseline_name=base_m,
            top_k=top_k,
        )
        # 替换一级标题为本次专题二级标题
        body_lines = body.splitlines()
        if body_lines and body_lines[0].startswith("# "):
            body_lines[0] = f"## {heading}"
        sections.append("\n".join(body_lines))
        sections.append("---")
        sections.append("")

    out_path.write_text("\n".join(sections), encoding="utf-8", newline="\n")


def write_analysis_markdown(
    error_data: dict[str, dict[str, dict[str, int]]],
    length_data: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    seen_data: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    models: list[str],
    out_path: Path,
) -> None:
    """将误差拆解、长度分层、Seen/Unseen 分层汇总写成可读 Markdown 报告。"""
    lines = [
        "# 深度误差拆解与分层评测报告",
        "",
        "> **指标与名词速查**：",
        "> - **五类错误**：漏召回（真实实体完全未检出）、边界切错（位置重叠且类别对但起止字偏移）、类别误判（起止字全对但实体类型错）、边界与类别均错（重叠且类型错）、误报实体（无中生有多标出的片段）。",
        "> - **训练集已见实体（Seen）**：实体文本在训练集中完整出现过；**未登录新实体（Unseen / OOV）**：实体文本从未在训练集中出现过，用来检验模型对生词的泛化能力。",
        "> - **实体严格 F1 / 召回率**：仅当实体的起始位置、结束位置和类别全部与标准答案一致时才计为正确。",
        "",
    ]

    for ds in ("msra", "resume", "weibo"):
        lines.extend([f"## {DATASET_LABELS[ds]}", ""])

        lines.append("### 1. 五类错误形态计数")
        lines.append("")
        lines.append("| 模型 | 漏召回 | 边界切错 | 类别误判 | 边界与类别均错 | 误报实体 | 错例合计 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in models:
            ec = error_data[ds][m]
            tot = sum(ec.values())
            lines.append(
                f"| {MODEL_LABELS[m]} | {ec['漏召回']} | {ec['边界切错']} | "
                f"{ec['类别误判']} | {ec['边界与类别均错']} | {ec['误报实体']} | **{tot}** |"
            )

        lines.extend(["", "### 2. 按实体长度分层严格 F1 与已见 / 未登录实体召回率", ""])
        lines.append("| 模型 | 短实体(1-2字) F1 | 中等实体(3-5字) F1 | 长实体(6+字) F1 | 训练集已见实体召回率 | 未登录新实体召回率 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for m in models:
            ld = length_data[ds][m]
            sd = seen_data[ds][m]
            lines.append(
                f"| {MODEL_LABELS[m]} | "
                f"{float(ld['1-2字']['f1'])*100:.2f}% | "
                f"{float(ld['3-5字']['f1'])*100:.2f}% | "
                f"{float(ld['6字及以上']['f1'])*100:.2f}% | "
                f"{float(sd['seen']['recall'])*100:.2f}% | "
                f"**{float(sd['unseen']['recall'])*100:.2f}%** |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 4 项深度误差拆解、自动画图与综合案例挖掘")
    parser.add_argument(
        "--copy-to-docs",
        action="store_true",
        help="将精选高清图同步复制到 docs/assets/ 方便直接写入报告与仓库展示",
    )
    args = parser.parse_args()

    setup_plot_style()
    cfg = load_config()
    datasets = ["msra", "resume", "weibo"]
    pred_data = load_all_predictions(datasets, MODEL_ORDER)

    # 仅保留三个数据集上全部就绪的模型
    available_models = [
        m for m in MODEL_ORDER if all(m in pred_data[ds] for ds in datasets)
    ]
    if not available_models:
        raise RuntimeError("未找到完整的预测文件，请先运行 HMM 与基线模型")

    full_scores: dict[str, dict[str, float]] = {ds: {} for ds in datasets}
    common_scores: dict[str, dict[str, float]] = {ds: {} for ds in datasets}
    msra_eval: dict[str, dict[str, Any]] = {}
    error_data: dict[str, dict[str, dict[str, int]]] = {ds: {} for ds in datasets}
    length_data: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {ds: {} for ds in datasets}
    seen_data: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {ds: {} for ds in datasets}

    common_types = set(cfg.get("common_entity_types", ["PER", "LOC", "ORG"]))

    for ds in datasets:
        seen_texts = build_seen_entity_texts(ds)
        align_map = cfg["datasets"][ds].get("common_align_map", {})
        for m in available_models:
            obj = pred_data[ds][m]
            res_full = evaluate_predictions(
                golds=obj["golds"],
                preds=obj["preds"],
                model_name=m,
                runtime_meta=obj["meta"],
            )
            full_scores[ds][m] = float(res_full["entity_strict"]["micro_f1"])
            if ds == "msra":
                msra_eval[m] = res_full

            res_common = evaluate_predictions(
                golds=obj["golds"],
                preds=obj["preds"],
                model_name=m,
                align_map=align_map or None,
                allowed_types=common_types,
                runtime_meta=obj["meta"],
            )
            common_scores[ds][m] = float(res_common["entity_strict"]["micro_f1"])

            error_data[ds][m] = compute_error_breakdown(obj["golds"], obj["preds"])
            length_data[ds][m] = compute_length_bucket_metrics(obj["golds"], obj["preds"])
            seen_data[ds][m] = compute_seen_unseen_recall(
                obj["sentences"], obj["golds"], obj["preds"], seen_texts
            )

    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    fig_paths = [
        fig_dir / "fig1_model_comparison.png",
        fig_dir / "fig2_error_breakdown.png",
        fig_dir / "fig3_entity_length.png",
        fig_dir / "fig4_seen_unseen.png",
        fig_dir / "fig5_speed_accuracy.png",
    ]

    plot_fig1_model_comparison(full_scores, common_scores, available_models, fig_paths[0])
    plot_fig2_error_breakdown(error_data, available_models, fig_paths[1])
    plot_fig3_entity_length(length_data, fig_paths[2])
    plot_fig4_seen_unseen(seen_data, available_models, fig_paths[3])
    plot_fig5_speed_accuracy(msra_eval, available_models, fig_paths[4])

    analysis_json = {
        "models": available_models,
        "error_breakdown": error_data,
        "entity_length": length_data,
        "seen_unseen": seen_data,
    }
    (metrics_dir / "deep_error_analysis.json").write_text(
        json.dumps(analysis_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    write_analysis_markdown(
        error_data,
        length_data,
        seen_data,
        available_models,
        metrics_dir / "deep_error_analysis.md",
    )
    generate_case_study_digest(pred_data, metrics_dir / "case_study_digest.md")

    if args.copy_to_docs:
        import shutil

        assets_dir = resolve_path("docs/assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        for p in fig_paths:
            shutil.copy2(p, assets_dir / p.name)
        for ds in datasets:
            hm = fig_dir / f"{ds}_hmm_base_trans_heatmap.png"
            if hm.exists():
                shutil.copy2(hm, assets_dir / hm.name)

    print("深度误差拆解与高清图表生成完成：")
    for p in fig_paths:
        print(f"  - {p}")
    print(f"  - {metrics_dir / 'deep_error_analysis.md'}")
    print(f"  - {metrics_dir / 'case_study_digest.md'}")


if __name__ == "__main__":
    main()
