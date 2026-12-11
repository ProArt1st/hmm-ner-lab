"""运行 HMM 基础版与验证集消融优化版，并导出三矩阵、热力图与统一预测文件。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions
from eval.io_utils import load_config, resolve_path
from hmm.model import HMMNERTagger


def _setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def save_matrices_and_heatmap(
    model: HMMNERTagger,
    dataset: str,
    tag_prefix: str = "hmm_base",
    top_k: int = 10,
) -> tuple[Path, Path]:
    """导出 π、A、B 矩阵文件、可读摘要与转移矩阵热力图。"""
    cfg = load_config()
    mat_dir = resolve_path(cfg["paths"]["matrices_dir"]) / f"{dataset}_{tag_prefix}"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    mat_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mats = model.export_matrices()
    id2tag: list[str] = mats["id2tag"]
    start_prob: dict[str, float] = mats["start_prob"]
    trans_prob: dict[str, dict[str, float]] = mats["trans_prob"]
    emit_lp: np.ndarray = mats["emit_logprob"]
    id2char: list[str] = mats["id2char"]

    # 1. 保存 JSON 版 π、A 与发射高频表
    (mat_dir / "start_prob.json").write_text(
        json.dumps(start_prob, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    (mat_dir / "trans_prob.json").write_text(
        json.dumps(trans_prob, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    top_emit: dict[str, list[dict[str, Any]]] = {}
    for t_idx, tag in enumerate(id2tag):
        row = emit_lp[t_idx]
        top_ids = np.argsort(row)[::-1][:top_k]
        top_emit[tag] = [
            {"char": id2char[int(c_idx)], "prob": round(math.exp(float(row[c_idx])), 6)}
            for c_idx in top_ids
        ]
    (mat_dir / "emit_top_prob.json").write_text(
        json.dumps(top_emit, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    # 2. 保存 CSV 版转移矩阵，方便直接进报告或 Excel
    with (mat_dir / "trans_prob.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prev\\curr", *id2tag])
        for p_tag in id2tag:
            writer.writerow([p_tag, *[f"{trans_prob[p_tag][c]:.6f}" for c in id2tag]])

    # 3. 生成终端和报告截图用可读摘要
    lines = [
        f"数据集: {dataset}  模型: {tag_prefix}  标注体系: {mats['scheme']}  词表字数: {mats['vocab_size']}",
        f"标签集合 ({len(id2tag)}): {', '.join(id2tag)}",
        "",
        "1. 初始概率矩阵 π（句首各标签概率）",
        "标签".ljust(10) + "".join(t.ljust(11) for t in id2tag),
        "概率".ljust(10) + "".join(f"{start_prob[t]:.4f}".ljust(11) for t in id2tag),
        "",
        "2. 状态转移概率矩阵 A（行：前一标签，列：当前标签）",
        "prev\\curr".ljust(11) + "".join(t.ljust(10) for t in id2tag),
    ]
    for p_tag in id2tag:
        row_str = "".join(f"{trans_prob[p_tag][c]:.4f}".ljust(10) for c in id2tag)
        lines.append(p_tag.ljust(11) + row_str)

    lines.extend(["", f"3. 发射概率矩阵 B（各标签概率最高的前 {top_k} 个字）"])
    for tag in id2tag:
        desc = "  ".join(f"{x['char']}:{x['prob']:.4f}" for x in top_emit[tag])
        lines.append(f"  {tag:10s} {desc}")

    (mat_dir / "matrix_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 4. 绘制状态转移矩阵热力图
    _setup_chinese_font()
    mat_arr = np.array(
        [[trans_prob[p][c] for c in id2tag] for p in id2tag],
        dtype=np.float64,
    )
    fig_size = max(6.5, len(id2tag) * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85), dpi=180)
    sns.heatmap(
        mat_arr,
        xticklabels=id2tag,
        yticklabels=id2tag,
        annot=len(id2tag) <= 17,
        fmt=".2f",
        annot_kws={"size": 7 if len(id2tag) > 10 else 8},
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "转移概率"},
        ax=ax,
    )
    ax.set_title(f"{dataset.upper()} 数据集 HMM 状态转移概率矩阵 A（{tag_prefix}）", fontsize=12)
    ax.set_xlabel("当前标签")
    ax.set_ylabel("前一标签")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    heatmap_path = fig_dir / f"{dataset}_{tag_prefix}_trans_heatmap.png"
    fig.savefig(heatmap_path, dpi=180)
    plt.close(fig)
    return mat_dir, heatmap_path


def run_ablation_and_eval(dataset: str) -> None:
    _, splits = load_dataset_splits(dataset)
    train_sents, train_tags = splits["train"]
    dev_sents, dev_tags = splits["dev"]
    test_sents, test_tags = splits["test"]

    # 1. 基础版 HMM（修复平滑漏填与回溯 bug，沿用默认 BIO + alpha=1.0 + uniform OOV）
    base_model = HMMNERTagger(
        scheme="BIO",
        emit_alpha=1.0,
        trans_alpha=1.0,
        start_alpha=1.0,
        oov_strategy="uniform",
        oov_floor=1e-6,
    )
    t0 = time.perf_counter()
    base_model.fit(train_sents, train_tags)
    base_train_sec = time.perf_counter() - t0

    base_dev_preds = base_model.predict(dev_sents)
    base_dev_f1 = float(
        evaluate_predictions(dev_tags, base_dev_preds, model_name="hmm_base_dev")[
            "entity_strict"
        ]["micro_f1"]
    )
    base_test_preds, base_infer_sec = measure_inference(base_model.predict, test_sents)
    save_prediction_and_meta(
        dataset=dataset,
        model_name="hmm_base",
        sentences=test_sents,
        golds=test_tags,
        preds=base_test_preds,
        train_seconds=base_train_sec,
        infer_seconds=base_infer_sec,
        extra_meta={
            "scheme": "BIO",
            "emit_alpha": 1.0,
            "trans_alpha": 1.0,
            "oov_strategy": "uniform",
            "dev_micro_f1": round(base_dev_f1, 6),
        },
    )
    mat_dir, heatmap_path = save_matrices_and_heatmap(
        base_model, dataset=dataset, tag_prefix="hmm_base"
    )
    base_res = evaluate_predictions(test_tags, base_test_preds, model_name="hmm_base")
    es_b = base_res["entity_strict"]
    print(
        f"[hmm_base | {dataset:6s}] "
        f"dev={base_dev_f1*100:5.2f}%  test Micro-F1={es_b['micro_f1']*100:5.2f}%  "
        f"P={es_b['precision']*100:5.2f}%  R={es_b['recall']*100:5.2f}%  "
        f"非法BIO={base_res['illegal_bio_transitions']}  train={base_train_sec:.3f}s"
    )

    # 2. 验证集系统消融搜索（严禁触碰 test 调参）
    ablation_configs: list[tuple[str, dict[str, Any]]] = [
        (
            "BIO 标注 + 平滑 α=1.0 + 未登录字均匀兜底（基础版）",
            {"scheme": "BIO", "emit_alpha": 1.0, "trans_alpha": 1.0, "oov_strategy": "uniform"},
        ),
        (
            "BIO 标注 + 平滑 α=0.1 + 未登录字均匀兜底",
            {"scheme": "BIO", "emit_alpha": 0.1, "trans_alpha": 0.1, "oov_strategy": "uniform"},
        ),
        (
            "BIO 标注 + 平滑 α=0.01 + 未登录字均匀兜底",
            {"scheme": "BIO", "emit_alpha": 0.01, "trans_alpha": 0.01, "oov_strategy": "uniform"},
        ),
        (
            "BIO 标注 + 平滑 α=1e-4 + 未登录字均匀兜底",
            {"scheme": "BIO", "emit_alpha": 1e-4, "trans_alpha": 1e-3, "oov_strategy": "uniform"},
        ),
        (
            "BIO 标注 + 平滑 α=0.01 + 低频字先验估计未登录字",
            {"scheme": "BIO", "emit_alpha": 0.01, "trans_alpha": 0.01, "oov_strategy": "hapax"},
        ),
        (
            "BIO 标注 + 平滑 α=1e-4 + 低频字先验估计未登录字",
            {"scheme": "BIO", "emit_alpha": 1e-4, "trans_alpha": 1e-3, "oov_strategy": "hapax"},
        ),
        (
            "BMES 细粒度标注 + 平滑 α=0.01 + 未登录字均匀兜底",
            {"scheme": "BMES", "emit_alpha": 0.01, "trans_alpha": 0.01, "oov_strategy": "uniform"},
        ),
        (
            "BMES 细粒度标注 + 平滑 α=1e-4 + 未登录字均匀兜底",
            {"scheme": "BMES", "emit_alpha": 1e-4, "trans_alpha": 1e-3, "oov_strategy": "uniform"},
        ),
        (
            "BMES 细粒度标注 + 平滑 α=0.01 + 低频字先验估计未登录字",
            {"scheme": "BMES", "emit_alpha": 0.01, "trans_alpha": 0.01, "oov_strategy": "hapax"},
        ),
        (
            "BMES 细粒度标注 + 平滑 α=1e-4 + 低频字先验估计未登录字",
            {"scheme": "BMES", "emit_alpha": 1e-4, "trans_alpha": 1e-3, "oov_strategy": "hapax"},
        ),
    ]

    ablation_records: list[dict[str, Any]] = []
    best_model: HMMNERTagger | None = None
    best_cfg_name = ""
    best_cfg_kwargs: dict[str, Any] = {}
    best_dev_f1 = -1.0
    best_train_sec = 0.0

    for name, kwargs in ablation_configs:
        m = HMMNERTagger(**kwargs)
        t_start = time.perf_counter()
        m.fit(train_sents, train_tags)
        tr_sec = time.perf_counter() - t_start

        d_preds = m.predict(dev_sents)
        d_res = evaluate_predictions(dev_tags, d_preds, model_name=name)
        d_es = d_res["entity_strict"]
        rec = {
            "config": name,
            "params": kwargs,
            "dev_precision": d_es["precision"],
            "dev_recall": d_es["recall"],
            "dev_micro_f1": d_es["micro_f1"],
            "dev_macro_f1": d_es["macro_f1"],
            "train_seconds": round(tr_sec, 4),
        }
        ablation_records.append(rec)
        if d_es["micro_f1"] > best_dev_f1:
            best_dev_f1 = float(d_es["micro_f1"])
            best_model = m
            best_cfg_name = name
            best_cfg_kwargs = kwargs
            best_train_sec = tr_sec

    assert best_model is not None

    # 3. 仅在选定最优配置后于测试集评测一次
    opt_test_preds, opt_infer_sec = measure_inference(best_model.predict, test_sents)
    save_prediction_and_meta(
        dataset=dataset,
        model_name="hmm_opt",
        sentences=test_sents,
        golds=test_tags,
        preds=opt_test_preds,
        train_seconds=best_train_sec,
        infer_seconds=opt_infer_sec,
        extra_meta={
            "selected_config": best_cfg_name,
            **best_cfg_kwargs,
            "dev_micro_f1": round(best_dev_f1, 6),
        },
    )
    opt_res = evaluate_predictions(test_tags, opt_test_preds, model_name="hmm_opt")
    es_o = opt_res["entity_strict"]
    print(
        f"[hmm_opt  | {dataset:6s}] "
        f"dev={best_dev_f1*100:5.2f}%  test Micro-F1={es_o['micro_f1']*100:5.2f}%  "
        f"P={es_o['precision']*100:5.2f}%  R={es_o['recall']*100:5.2f}%  "
        f"非法BIO={opt_res['illegal_bio_transitions']}  best=({best_cfg_name})"
    )

    # 4. 导出消融记录表
    cfg = load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{dataset}_hmm_ablation.json").write_text(
        json.dumps(ablation_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    md_lines = [
        f"## {dataset.upper()} HMM 优化消融实验（在验证集上逐项对比选优）",
        "",
        "| 配置方案 | 验证集精确率 P | 验证集召回率 R | 验证集微平均 F1 | 验证集宏平均 F1 | 训练耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_records:
        mark = " ★" if r["config"] == best_cfg_name else ""
        md_lines.append(
            f"| {r['config']}{mark} | {r['dev_precision']*100:.2f}% | "
            f"{r['dev_recall']*100:.2f}% | **{r['dev_micro_f1']*100:.2f}%** | "
            f"{r['dev_macro_f1']*100:.2f}% | {r['train_seconds']:.3f}s |"
        )
    md_lines.extend(
        [
            "",
            f"> 测试集最终对比：HMM 基础版微平均 F1 = **{es_b['micro_f1']*100:.2f}%** → "
            f"HMM 优化版（{best_cfg_name}）微平均 F1 = **{es_o['micro_f1']*100:.2f}%** "
            f"（变化 {(es_o['micro_f1'] - es_b['micro_f1'])*100:+.2f} 个百分点）。",
            "> 术语速查：**BIO**=区分实体开头 B / 内部 I / 非实体 O；**BMES**=进一步区分开头 B / 中间 M / 结尾 E / 单字 S，更利于找准长实体结束边界；"
            "**平滑 α**=避免未出现字概率归零的加权常数；**低频字先验估计未登录字**=用训练集中仅出现 1 次的生僻字在各标签上的分布，代替所有标签均分概率来估计测试集生词。",
            f"> 三矩阵目录：`{mat_dir}`，转移热力图：`{heatmap_path}`。",
        ]
    )
    (metrics_dir / f"{dataset}_hmm_ablation.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 HMM 基础版与验证集消融优化版")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    args = parser.parse_args()
    for ds in args.datasets:
        run_ablation_and_eval(ds)


if __name__ == "__main__":
    main()
