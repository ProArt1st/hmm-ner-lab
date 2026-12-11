"""HMM 模块单元测试。"""

from __future__ import annotations

import math
import unittest

from eval.io_utils import find_illegal_bio_transitions
from hmm.model import HMMNERTagger, bio_to_bmes, bmes_to_bio


class TestHMMModel(unittest.TestCase):
    def test_bio_bmes_roundtrip(self) -> None:
        samples = [
            ["O", "B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "I-ORG", "I-ORG", "I-ORG"],
            ["B-PER", "B-LOC", "I-LOC", "B-ORG"],
            ["O", "O"],
        ]
        for seq in samples:
            bmes = bio_to_bmes(seq)
            self.assertEqual(bmes_to_bio(bmes), seq)
        self.assertEqual(
            bio_to_bmes(["B-PER", "I-PER", "O", "B-LOC", "B-ORG", "I-ORG", "I-ORG"]),
            ["B-PER", "E-PER", "O", "S-LOC", "B-ORG", "M-ORG", "E-ORG"],
        )

    def test_no_illegal_transitions_and_normalized_matrices(self) -> None:
        train_sents = [
            list("张三在北京大学工作。"),
            list("李四去上海复旦大学。"),
            list("王五毕业于清华大学。"),
        ]
        train_tags = [
            ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "I-ORG", "I-ORG", "O", "O", "O"],
            ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "I-ORG", "I-ORG", "O"],
            ["B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG", "I-ORG", "I-ORG", "O"],
        ]

        for scheme in ("BIO", "BMES"):
            for oov_strategy in ("uniform", "hapax"):
                model = HMMNERTagger(
                    scheme=scheme,
                    emit_alpha=0.01,
                    trans_alpha=0.01,
                    oov_strategy=oov_strategy,
                )
                model.fit(train_sents, train_tags)
                mats = model.export_matrices()

                # 初始概率求和为 1
                self.assertAlmostEqual(sum(mats["start_prob"].values()), 1.0, places=5)
                # 转移矩阵每行求和为 1
                for row in mats["trans_prob"].values():
                    self.assertAlmostEqual(sum(row.values()), 1.0, places=5)

                # 包含未登录生僻字与已知字跨标签组合，绝不应输出非法 BIO 转移
                test_sents = [
                    list("赵六在复旦大学学习生僻字龑。"),
                    list("龑龘在上海工作。"),
                ]
                preds = model.predict(test_sents)
                for pred_seq in preds:
                    self.assertEqual(find_illegal_bio_transitions(pred_seq), [])

                # 发射矩阵不应包含 -inf
                assert model.emit_logprob is not None
                self.assertTrue(all(math.isfinite(float(x)) for x in model.emit_logprob.ravel()))


if __name__ == "__main__":
    unittest.main()
