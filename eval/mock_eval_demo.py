"""模拟评测脚本：用构造的中文 NER 样本跑通 evaluate 与 case_study 全流程。"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from eval.case_study import find_win_cases, format_case_study_markdown
from eval.evaluate import evaluate_predictions, format_summary_markdown, save_results
from eval.io_utils import load_config, read_pred_file, resolve_path, write_pred_file


def _tag_sentence(text: str, entities: list[tuple[str, int, int]]) -> list[str]:
    """按 (实体类型, 起始下标, 结束下标开区间) 构造标准 BIO 标签序列。"""
    tags = ["O"] * len(text)
    for etype, start, end in entities:
        tags[start] = f"B-{etype}"
        for idx in range(start + 1, end):
            tags[idx] = f"I-{etype}"
    return tags


def build_mock_dataset() -> tuple[list[list[str]], list[list[str]], dict[str, list[list[str]]], dict[str, dict[str, float]]]:
    """构造 6 句中文新闻样本与 4 个模型的模拟预测，覆盖各类典型错误。"""
    raw_samples: list[tuple[str, list[tuple[str, int, int]]]] = [
        ("张伟毕业于北京大学计算机学院，现居北京市海淀区。", [("PER", 0, 2), ("ORG", 5, 14), ("LOC", 17, 23)]),
        ("李娜昨天在上海浦东国际机场搭乘航班前往深圳。", [("PER", 0, 2), ("LOC", 5, 13), ("LOC", 19, 21)]),
        ("中国科学院自动化研究所发布最新自然语言处理评测报告。", [("ORG", 0, 11)]),
        ("王明前往杭州阿里巴巴总部参加人工智能技术交流会。", [("PER", 0, 2), ("LOC", 4, 6), ("ORG", 6, 10)]),
        ("今天天气晴朗，很多市民选择去公园散步放松心情。", []),
        ("陈思远曾在复旦大学附属中山医院实习半年时间。", [("PER", 0, 3), ("ORG", 5, 15)]),
    ]

    sentences = [list(text) for text, _ in raw_samples]
    golds = [_tag_sentence(text, ents) for text, ents in raw_samples]

    # 1) CRF 强基线：几乎全对，仅第 6 句把附属医院边界略切短
    crf_preds = [
        _tag_sentence(raw_samples[0][0], [("PER", 0, 2), ("ORG", 5, 14), ("LOC", 17, 23)]),
        _tag_sentence(raw_samples[1][0], [("PER", 0, 2), ("LOC", 5, 13), ("LOC", 19, 21)]),
        _tag_sentence(raw_samples[2][0], [("ORG", 0, 11)]),
        _tag_sentence(raw_samples[3][0], [("PER", 0, 2), ("LOC", 4, 6), ("ORG", 6, 10)]),
        _tag_sentence(raw_samples[4][0], []),
        _tag_sentence(raw_samples[5][0], [("PER", 0, 3), ("ORG", 5, 9)]),
    ]

    # 2) HMM + 维特比：整体表现良好，长复合机构名有 1 处切分误差，但无非法转移
    hmm_preds = [
        _tag_sentence(raw_samples[0][0], [("PER", 0, 2), ("ORG", 5, 14), ("LOC", 17, 23)]),
        _tag_sentence(raw_samples[1][0], [("PER", 0, 2), ("LOC", 5, 13), ("LOC", 19, 21)]),
        _tag_sentence(raw_samples[2][0], [("ORG", 0, 11)]),
        _tag_sentence(raw_samples[3][0], [("PER", 0, 2), ("LOC", 4, 6), ("ORG", 6, 10)]),
        _tag_sentence(raw_samples[4][0], []),
        _tag_sentence(raw_samples[5][0], [("PER", 0, 3), ("ORG", 5, 9), ("ORG", 11, 15)]),
    ]

    # 3) jieba 词性映射基线：典型边界切碎（把北京大学切为北京 LOC）+ 漏召回长机构名 + 1 处误报
    jieba_preds = [
        _tag_sentence(raw_samples[0][0], [("PER", 0, 2), ("LOC", 5, 7), ("LOC", 17, 20)]),
        _tag_sentence(raw_samples[1][0], [("PER", 0, 2), ("LOC", 5, 7), ("LOC", 19, 21)]),
        _tag_sentence(raw_samples[2][0], [("LOC", 0, 2)]),
        _tag_sentence(raw_samples[3][0], [("PER", 0, 2), ("LOC", 4, 6), ("PER", 6, 10)]),
        _tag_sentence(raw_samples[4][0], [("LOC", 14, 16)]),
        _tag_sentence(raw_samples[5][0], [("PER", 0, 3), ("ORG", 5, 9)]),
    ]

    # 4) 单字发射投票（无状态转移）：出现非法 BIO 转移（O -> I-ORG, B-LOC -> I-ORG）
    unigram_s0 = list(golds[0])
    unigram_s0[5] = "O"  # 导致第 6 字变成 O -> I-ORG 非法转移
    unigram_s2 = list(golds[2])
    unigram_s2[0] = "B-LOC"  # 导致第 1 字变成 B-LOC -> I-ORG 跨类非法转移
    unigram_s3 = _tag_sentence(raw_samples[3][0], [("PER", 0, 2), ("LOC", 4, 6)])
    unigram_preds = [
        unigram_s0,
        _tag_sentence(raw_samples[1][0], [("PER", 0, 2), ("LOC", 19, 21)]),
        unigram_s2,
        unigram_s3,
        _tag_sentence(raw_samples[4][0], []),
        _tag_sentence(raw_samples[5][0], [("PER", 0, 3)]),
    ]

    model_preds = {
        "crf": crf_preds,
        "hmm_viterbi": hmm_preds,
        "jieba_posseg": jieba_preds,
        "unigram_vote": unigram_preds,
    }
    runtime_metas = {
        "crf": {"train_seconds": 18.4, "sentences_per_sec": 860.0},
        "hmm_viterbi": {"train_seconds": 0.42, "sentences_per_sec": 3420.0},
        "jieba_posseg": {"train_seconds": 0.0, "sentences_per_sec": 1950.0},
        "unigram_vote": {"train_seconds": 0.15, "sentences_per_sec": 8500.0},
    }
    return sentences, golds, model_preds, runtime_metas


def run_mock_pipeline(save_to_outputs: bool = False) -> None:
    sentences, golds, model_preds, runtime_metas = build_mock_dataset()

    with tempfile.TemporaryDirectory() as tmp_dir:
        pred_dir = Path(tmp_dir)
        pred_paths: dict[str, Path] = {}
        for model_name, preds in model_preds.items():
            pred_path = pred_dir / f"mock_{model_name}.pred.txt"
            write_pred_file(pred_path, sentences, golds, preds)
            meta_path = pred_dir / f"mock_{model_name}.meta.json"
            meta_path.write_text(
                json.dumps(runtime_metas[model_name], ensure_ascii=False, indent=2),
                encoding="utf-8",
                newline="\n",
            )
            pred_paths[model_name] = pred_path

        # 走真实文件读取链路验证端到端读写与评测
        eval_results = []
        loaded_preds: dict[str, list[list[str]]] = {}
        for model_name, pred_path in pred_paths.items():
            s_toks, s_golds, s_preds = read_pred_file(pred_path)
            assert s_toks == sentences and s_golds == golds
            loaded_preds[model_name] = s_preds
            eval_results.append(
                evaluate_predictions(
                    golds=s_golds,
                    preds=s_preds,
                    model_name=model_name,
                    runtime_meta=runtime_metas[model_name],
                )
            )

        eval_results.sort(key=lambda x: x["entity_strict"]["micro_f1"], reverse=True)
        summary_md = format_summary_markdown(eval_results, title="模拟数据集（mock）模型评测汇总")
        print(summary_md)

        cases_vs_jieba = find_win_cases(
            sentences=sentences,
            golds=golds,
            target_preds=loaded_preds["hmm_viterbi"],
            baseline_preds=loaded_preds["jieba_posseg"],
        )
        md_jieba = format_case_study_markdown(
            cases=cases_vs_jieba,
            target_name="hmm_viterbi",
            baseline_name="jieba_posseg",
            top_k=5,
        )
        print(md_jieba)

        cases_vs_unigram = find_win_cases(
            sentences=sentences,
            golds=golds,
            target_preds=loaded_preds["hmm_viterbi"],
            baseline_preds=loaded_preds["unigram_vote"],
        )
        md_unigram = format_case_study_markdown(
            cases=cases_vs_unigram,
            target_name="hmm_viterbi",
            baseline_name="unigram_vote",
            top_k=5,
        )
        print(md_unigram)

        if save_to_outputs:
            config = load_config()
            out_dir = resolve_path(config["paths"]["metrics_dir"])
            j_path, c_path, m_path = save_results(
                eval_results,
                out_dir=out_dir,
                prefix="mock_demo",
                title="模拟数据集（mock）模型评测汇总",
            )
            cs_jieba_path = out_dir / "mock_case_study_hmm_vs_jieba.md"
            cs_uni_path = out_dir / "mock_case_study_hmm_vs_unigram.md"
            cs_jieba_path.write_text(md_jieba, encoding="utf-8", newline="\n")
            cs_uni_path.write_text(md_unigram, encoding="utf-8", newline="\n")
            print(
                "已将模拟评测产物写入 outputs/metrics/：\n"
                f"- {j_path}\n- {c_path}\n- {m_path}\n- {cs_jieba_path}\n- {cs_uni_path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行模拟 NER 评测与案例分析全流程演示")
    parser.add_argument(
        "--save",
        action="store_true",
        help="将模拟评测的表格与案例报告保存到 outputs/metrics/，方便直接查看或截图",
    )
    args = parser.parse_args()
    run_mock_pipeline(save_to_outputs=args.save)


if __name__ == "__main__":
    main()
