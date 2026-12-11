"""HMM + 维特比核心实现（修复平滑漏填与回溯负索引缺陷，并支持 BMES 与低频 OOV 优化）。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from eval.io_utils import parse_tag


def bio_to_bmes(tags: list[str]) -> list[str]:
    """将标准 BIO 标签序列无损转换为 BMES 标签序列。"""
    n = len(tags)
    out: list[str] = []
    for i, tag in enumerate(tags):
        prefix, etype = parse_tag(tag)
        if prefix == "O" or not etype:
            out.append("O")
            continue
        next_is_same_i = (i + 1 < n) and (tags[i + 1] == f"I-{etype}")
        if prefix == "B":
            out.append(f"B-{etype}" if next_is_same_i else f"S-{etype}")
        elif prefix == "I":
            out.append(f"M-{etype}" if next_is_same_i else f"E-{etype}")
        else:
            out.append("O")
    return out


def bmes_to_bio(tags: list[str]) -> list[str]:
    """将 BMES 标签序列转回全组统一的 BIO 标签序列。"""
    out: list[str] = []
    for tag in tags:
        prefix, etype = parse_tag(tag)
        if prefix == "O" or not etype:
            out.append("O")
        elif prefix in ("B", "S"):
            out.append(f"B-{etype}")
        elif prefix in ("M", "E"):
            out.append(f"I-{etype}")
        else:
            out.append("O")
    return out


def _is_legal_start(tag: str, scheme: str) -> bool:
    prefix, _ = parse_tag(tag)
    if scheme == "BIO":
        return prefix in ("O", "B")
    return prefix in ("O", "B", "S")


def _is_legal_end(tag: str, scheme: str) -> bool:
    if scheme == "BIO":
        return True
    prefix, _ = parse_tag(tag)
    return prefix in ("O", "E", "S")


def _is_legal_transition(prev_tag: str, curr_tag: str, scheme: str) -> bool:
    p_pre, p_type = parse_tag(prev_tag)
    c_pre, c_type = parse_tag(curr_tag)
    if scheme == "BIO":
        if c_pre == "I":
            return p_pre in ("B", "I") and p_type == c_type
        return True

    # BMES 合法转移规则
    if p_pre in ("B", "M"):
        return c_pre in ("M", "E") and c_type == p_type
    return c_pre in ("O", "B", "S")


class HMMNERTagger:
    """支持 BIO / BMES 标注体系、可调平滑与 OOV 发射估计的 HMM + 维特比模型。"""

    def __init__(
        self,
        scheme: str = "BIO",
        emit_alpha: float = 1.0,
        trans_alpha: float = 1.0,
        start_alpha: float = 1.0,
        oov_strategy: str = "uniform",
        oov_floor: float = 1e-6,
        rare_threshold: int = 1,
    ) -> None:
        if scheme not in ("BIO", "BMES"):
            raise ValueError(f"不支持的标注体系：{scheme}")
        if oov_strategy not in ("uniform", "hapax"):
            raise ValueError(f"不支持的未登录字策略：{oov_strategy}")

        self.scheme = scheme
        self.emit_alpha = emit_alpha
        self.trans_alpha = trans_alpha
        self.start_alpha = start_alpha
        self.oov_strategy = oov_strategy
        self.oov_floor = oov_floor
        self.rare_threshold = rare_threshold

        self.id2tag: list[str] = []
        self.tag2id: dict[str, int] = {}
        self.char2id: dict[str, int] = {}
        self.id2char: list[str] = []

        self.start_logprob: np.ndarray | None = None
        self.trans_logprob: np.ndarray | None = None
        self.emit_logprob: np.ndarray | None = None
        self.oov_logprob: np.ndarray | None = None
        self.end_mask: np.ndarray | None = None

    def _build_tagset(self, tag_seqs: list[list[str]]) -> list[str]:
        types = sorted(
            {
                parse_tag(t)[1]
                for seq in tag_seqs
                for t in seq
                if parse_tag(t)[1]
            }
        )
        prefixes = ("B", "I") if self.scheme == "BIO" else ("B", "M", "E", "S")
        tagset = ["O"]
        for etype in types:
            for pre in prefixes:
                tagset.append(f"{pre}-{etype}")
        return tagset

    def fit(self, sentences: list[list[str]], bio_tag_seqs: list[list[str]]) -> None:
        work_tags = (
            [bio_to_bmes(seq) for seq in bio_tag_seqs]
            if self.scheme == "BMES"
            else bio_tag_seqs
        )

        self.id2tag = self._build_tagset(work_tags)
        self.tag2id = {t: i for i, t in enumerate(self.id2tag)}
        num_tags = len(self.id2tag)

        start_counts = Counter()
        trans_counts: dict[str, Counter[str]] = defaultdict(Counter)
        emit_counts: dict[str, Counter[str]] = defaultdict(Counter)
        tag_totals = Counter()
        char_totals = Counter()

        for chars, tags in zip(sentences, work_tags):
            if not chars:
                continue
            start_counts[tags[0]] += 1
            for i, (ch, tag) in enumerate(zip(chars, tags)):
                tag_totals[tag] += 1
                emit_counts[tag][ch] += 1
                char_totals[ch] += 1
                if i > 0:
                    trans_counts[tags[i - 1]][tag] += 1

        self.id2char = sorted(char_totals.keys())
        self.char2id = {ch: i for i, ch in enumerate(self.id2char)}
        vocab_size = len(self.id2char)

        # 1. 初始概率矩阵 π（仅对合法句首标签平滑归一化，非法句首保持 -inf）
        legal_start_ids = [
            i for i, t in enumerate(self.id2tag) if _is_legal_start(t, self.scheme)
        ]
        start_total = sum(start_counts[self.id2tag[i]] for i in legal_start_ids)
        start_denom = start_total + self.start_alpha * len(legal_start_ids)
        start_lp = np.full(num_tags, -np.inf, dtype=np.float64)
        for idx in legal_start_ids:
            cnt = start_counts[self.id2tag[idx]]
            start_lp[idx] = math.log((cnt + self.start_alpha) / start_denom)
        self.start_logprob = start_lp

        # 2. 状态转移矩阵 A（仅对合法转移平滑归一化，非法转移严格保持 -inf）
        trans_lp = np.full((num_tags, num_tags), -np.inf, dtype=np.float64)
        for p_idx, p_tag in enumerate(self.id2tag):
            legal_next = [
                c_idx
                for c_idx, c_tag in enumerate(self.id2tag)
                if _is_legal_transition(p_tag, c_tag, self.scheme)
            ]
            row_sum = sum(trans_counts[p_tag][self.id2tag[c]] for c in legal_next)
            denom = row_sum + self.trans_alpha * len(legal_next)
            for c_idx in legal_next:
                cnt = trans_counts[p_tag][self.id2tag[c_idx]]
                trans_lp[p_idx, c_idx] = math.log((cnt + self.trans_alpha) / denom)
        self.trans_logprob = trans_lp

        # 3. 发射概率矩阵 B（修复关键点：所有词表内字符统一用加 α 默认底值初始化，杜绝 -inf）
        emit_lp = np.empty((num_tags, vocab_size), dtype=np.float64)
        for t_idx, tag in enumerate(self.id2tag):
            denom = tag_totals[tag] + self.emit_alpha * vocab_size
            emit_lp[t_idx, :] = math.log(self.emit_alpha / denom)
            for ch, cnt in emit_counts[tag].items():
                emit_lp[t_idx, self.char2id[ch]] = math.log((cnt + self.emit_alpha) / denom)
        self.emit_logprob = emit_lp

        # 4. 未登录字（OOV）发射对数概率向量
        if self.oov_strategy == "uniform":
            self.oov_logprob = np.full(num_tags, math.log(self.oov_floor), dtype=np.float64)
        else:
            # 用低频字（如出现 <= rare_threshold 次的生僻字）在各标签上的经验分布估计 OOV
            rare_chars = {ch for ch, cnt in char_totals.items() if cnt <= self.rare_threshold}
            rare_tag_counts = np.zeros(num_tags, dtype=np.float64)
            for t_idx, tag in enumerate(self.id2tag):
                rare_tag_counts[t_idx] = sum(
                    cnt for ch, cnt in emit_counts[tag].items() if ch in rare_chars
                )
            # 按 P(OOV | tag) ∝ P(rare_char, tag) / P(tag) 归一化为标签条件下发射概率
            oov_lp = np.empty(num_tags, dtype=np.float64)
            for t_idx, tag in enumerate(self.id2tag):
                denom = tag_totals[tag] + self.emit_alpha * (vocab_size + 1)
                # 将该标签下的低频字平均质量作为单个未登录字的发射先验
                rare_rate = (rare_tag_counts[t_idx] + self.emit_alpha) / denom
                oov_lp[t_idx] = math.log(max(rare_rate / max(len(rare_chars), 1), 1e-12))
            self.oov_logprob = oov_lp

        # 5. 合法句尾掩码（BIO 全合法；BMES 禁止以未闭合的 B-/M- 结尾）
        end_mask = np.zeros(num_tags, dtype=np.float64)
        for idx, tag in enumerate(self.id2tag):
            if not _is_legal_end(tag, self.scheme):
                end_mask[idx] = -np.inf
        self.end_mask = end_mask

    def _emit_vec(self, char: str) -> np.ndarray:
        assert self.emit_logprob is not None and self.oov_logprob is not None
        cid = self.char2id.get(char)
        if cid is not None:
            return self.emit_logprob[:, cid]
        return self.oov_logprob

    def viterbi(self, chars: list[str]) -> list[str]:
        assert (
            self.start_logprob is not None
            and self.trans_logprob is not None
            and self.end_mask is not None
        )
        n = len(chars)
        if n == 0:
            return []

        num_tags = len(self.id2tag)
        backpointer = np.zeros((n, num_tags), dtype=np.int32)
        dp = self.start_logprob + self._emit_vec(chars[0])

        for t in range(1, n):
            # scores[prev, curr] = dp[prev] + trans[prev, curr]
            scores = dp[:, None] + self.trans_logprob
            best_prev = np.argmax(scores, axis=0)
            best_scores = scores[best_prev, np.arange(num_tags)]
            dp = best_scores + self._emit_vec(chars[t])
            backpointer[t] = best_prev

        final_scores = dp + self.end_mask
        last_idx = int(np.argmax(final_scores))
        if not np.isfinite(final_scores[last_idx]):
            return ["O"] * n

        path = [last_idx]
        for t in range(n - 1, 0, -1):
            path.append(int(backpointer[t, path[-1]]))
        path.reverse()

        raw_tags = [self.id2tag[i] for i in path]
        return bmes_to_bio(raw_tags) if self.scheme == "BMES" else raw_tags

    def predict(self, sentences: list[list[str]]) -> list[list[str]]:
        return [self.viterbi(chars) for chars in sentences]

    def export_matrices(self) -> dict[str, Any]:
        assert (
            self.start_logprob is not None
            and self.trans_logprob is not None
            and self.emit_logprob is not None
        )
        start_probs = {
            tag: round(math.exp(float(lp)), 8) if np.isfinite(lp) else 0.0
            for tag, lp in zip(self.id2tag, self.start_logprob)
        }
        trans_probs = {
            p_tag: {
                c_tag: round(math.exp(float(lp)), 8) if np.isfinite(lp) else 0.0
                for c_tag, lp in zip(self.id2tag, row)
            }
            for p_tag, row in zip(self.id2tag, self.trans_logprob)
        }
        return {
            "scheme": self.scheme,
            "id2tag": list(self.id2tag),
            "vocab_size": len(self.id2char),
            "start_prob": start_probs,
            "trans_prob": trans_probs,
            "emit_logprob": self.emit_logprob,
            "id2char": list(self.id2char),
        }
