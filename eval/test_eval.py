"""eval 模块单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval.case_study import find_win_cases
from eval.evaluate import evaluate_predictions
from eval.io_utils import (
    extract_strict_bio_entities,
    find_illegal_bio_transitions,
    read_bio_file,
    read_pred_file,
    remap_and_filter_tags,
    write_pred_file,
)


class TestEvalSuite(unittest.TestCase):
    def test_pred_file_roundtrip_and_bio_read(self) -> None:
        sentences = [list("张三在北京工作。"), list("清华大学。")]
        golds = [
            ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O", "O", "O"],
            ["B-ORG", "I-ORG", "I-ORG", "I-ORG", "O"],
        ]
        preds = [
            ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O", "O", "O"],
            ["B-LOC", "I-LOC", "O", "O", "O"],
        ]

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "msra_test.pred.txt"
            write_pred_file(pred_path, sentences, golds, preds)
            r_sents, r_golds, r_preds = read_pred_file(pred_path)
            self.assertEqual(r_sents, sentences)
            self.assertEqual(r_golds, golds)
            self.assertEqual(r_preds, preds)

            bio_path = Path(tmp) / "sample.bio"
            bio_path.write_text("张\tB-PER\n三\tI-PER\n\n北\tB-LOC\n京\tI-LOC\n", encoding="utf-8")
            b_sents, b_tags = read_bio_file(bio_path)
            self.assertEqual(b_sents, [["张", "三"], ["北", "京"]])
            self.assertEqual(b_tags, [["B-PER", "I-PER"], ["B-LOC", "I-LOC"]])

    def test_illegal_bio_transitions_and_strict_extraction(self) -> None:
        tags = ["I-PER", "O", "I-ORG", "B-LOC", "I-ORG", "B-PER", "I-PER"]
        illegal = find_illegal_bio_transitions(tags)
        self.assertEqual(
            illegal,
            [
                (0, "<START>", "I-PER"),
                (2, "O", "I-ORG"),
                (4, "B-LOC", "I-ORG"),
            ],
        )
        entities = extract_strict_bio_entities(tags)
        self.assertEqual(entities, [("LOC", 3, 4), ("PER", 5, 7)])

    def test_align_and_filter_tags(self) -> None:
        seqs = [["B-NAME", "I-NAME", "O", "B-TITLE", "I-TITLE", "B-ORG", "I-ORG"]]
        mapped = remap_and_filter_tags(
            seqs,
            align_map={"NAME": "PER"},
            allowed_types={"PER", "LOC", "ORG"},
        )
        self.assertEqual(
            mapped,
            [["B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG"]],
        )

    def test_evaluate_predictions_strict_vs_accuracy(self) -> None:
        golds = [["B-PER", "I-PER", "O", "O", "O", "O", "O", "O", "O", "O"]]
        all_o_preds = [["O"] * 10]
        res = evaluate_predictions(golds, all_o_preds, model_name="all_o")
        self.assertAlmostEqual(res["token"]["accuracy"], 0.8)
        self.assertAlmostEqual(res["o_ratio"], 0.8)
        self.assertAlmostEqual(res["entity_strict"]["micro_f1"], 0.0)
        self.assertEqual(res["illegal_bio_transitions"], 0)

    def test_case_study_error_classification(self) -> None:
        sentences = [
            list("北京大学在海淀。"),
            list("张三去上海。"),
        ]
        golds = [
            ["B-ORG", "I-ORG", "I-ORG", "I-ORG", "O", "B-LOC", "I-LOC", "O"],
            ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"],
        ]
        hmm_preds = golds
        # 第 1 句：边界与类别均错（北京 LOC）+ 非法 BIO 转移（I-LOC）；第 2 句：类别误判（张三 ORG）+ 漏召回（上海）
        base_preds = [
            ["B-LOC", "I-LOC", "O", "O", "O", "O", "I-LOC", "O"],
            ["B-ORG", "I-ORG", "O", "O", "O", "O"],
        ]
        cases = find_win_cases(sentences, golds, hmm_preds, base_preds)
        self.assertEqual(len(cases), 2)
        by_idx = {c["sentence_index"]: c for c in cases}
        self.assertIn("非法BIO转移", by_idx[0]["error_types"])
        self.assertIn("边界与类别均错", by_idx[0]["error_types"])
        self.assertIn("类别误判", by_idx[1]["error_types"])
        self.assertIn("漏召回", by_idx[1]["error_types"])


if __name__ == "__main__":
    unittest.main()
