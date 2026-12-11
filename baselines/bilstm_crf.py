"""基线 5：PyTorch BiLSTM-CRF（纯 PyTorch 线性链 CRF，在 GPU 上按验证集早停训练）。"""

from __future__ import annotations

import argparse
import copy
import random
import time
import unicodedata
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from baselines.common import (
    load_dataset_splits,
    measure_inference,
    save_prediction_and_meta,
)
from eval.evaluate import evaluate_predictions
from eval.io_utils import load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def char_type_id(ch: str) -> int:
    if ch.isdigit():
        return 1
    if ch.isascii() and ch.isalpha():
        return 2
    if unicodedata.category(ch).startswith("P"):
        return 3
    if "\u4e00" <= ch <= "\u9fff":
        return 4
    return 5


class NERDataset(Dataset):
    def __init__(
        self,
        sentences: list[list[str]],
        tag_seqs: list[list[str]],
        char2id: dict[str, int],
        tag2id: dict[str, int],
    ) -> None:
        self.items = [
            (
                [char2id.get(ch, 1) for ch in s],
                [char_type_id(ch) for ch in s],
                [tag2id[t] for t in y],
            )
            for s, y in zip(sentences, tag_seqs)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], list[int]]:
        return self.items[idx]


def collate_batch(
    batch: list[tuple[list[int], list[int], list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    lengths = [len(x[0]) for x in batch]
    max_len = max(lengths)
    bsz = len(batch)

    char_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    type_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    tag_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (c_seq, t_seq, y_seq) in enumerate(batch):
        L = len(c_seq)
        char_ids[i, :L] = torch.tensor(c_seq, dtype=torch.long)
        type_ids[i, :L] = torch.tensor(t_seq, dtype=torch.long)
        tag_ids[i, :L] = torch.tensor(y_seq, dtype=torch.long)
        mask[i, :L] = True

    return char_ids, type_ids, tag_ids, mask, lengths


class LinearChainCRF(nn.Module):
    """批量向量化线性链 CRF（精确前向配分函数 + 维特比解码）。"""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        log_z = self._compute_log_partition(emissions, mask)
        gold_score = self._compute_gold_score(emissions, tags, mask)
        return (log_z - gold_score).mean()

    def _compute_log_partition(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # emissions: (B, T, C), mask: (B, T)
        _, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)

        for t in range(1, seq_len):
            emit_t = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_t
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            mask_t = mask[:, t].unsqueeze(1)
            score = torch.where(mask_t, next_score, score)

        score = score + self.end_transitions
        return torch.logsumexp(score, dim=1)

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = emissions.shape
        batch_idx = torch.arange(bsz, device=emissions.device)

        score = self.start_transitions[tags[:, 0]] + emissions[batch_idx, 0, tags[:, 0]]
        for t in range(1, seq_len):
            mask_t = mask[:, t].float()
            trans_score = self.transitions[tags[:, t - 1], tags[:, t]]
            emit_score = emissions[batch_idx, t, tags[:, t]]
            score = score + (trans_score + emit_score) * mask_t

        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags[batch_idx, last_idx]
        score = score + self.end_transitions[last_tags]
        return score

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        bsz, seq_len, num_tags = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)
        history: list[torch.Tensor] = []

        for t in range(1, seq_len):
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C, C)
            best_score, best_prev = next_score.max(dim=1)  # (B, C)
            best_score = best_score + emissions[:, t]
            mask_t = mask[:, t].unsqueeze(1)
            score = torch.where(mask_t, best_score, score)
            history.append(best_prev)

        score = score + self.end_transitions
        seq_ends = mask.long().sum(dim=1) - 1
        best_last_tags = score.argmax(dim=1).tolist()

        # history 转为 CPU 列表做回溯，开销极低
        hist_cpu = [h.cpu().tolist() for h in history]
        results: list[list[int]] = []
        for i in range(bsz):
            end_pos = int(seq_ends[i].item())
            path = [best_last_tags[i]]
            for t in range(end_pos - 1, -1, -1):
                path.append(hist_cpu[t][i][path[-1]])
            path.reverse()
            results.append(path)
        return results


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        emb_dim: int = 128,
        type_dim: int = 16,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.type_emb = nn.Embedding(6, type_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=emb_dim + type_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def _encode(
        self,
        char_ids: torch.Tensor,
        type_ids: torch.Tensor,
        lengths: list[int],
    ) -> torch.Tensor:
        x = torch.cat([self.char_emb(char_ids), self.type_emb(type_ids)], dim=-1)
        x = self.emb_drop(x)
        packed = pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=char_ids.size(1)
        )
        return self.classifier(self.out_drop(out))

    def forward(
        self,
        char_ids: torch.Tensor,
        type_ids: torch.Tensor,
        tag_ids: torch.Tensor,
        mask: torch.Tensor,
        lengths: list[int],
    ) -> torch.Tensor:
        emissions = self._encode(char_ids, type_ids, lengths)
        return self.crf.neg_log_likelihood(emissions, tag_ids, mask)

    @torch.no_grad()
    def predict_batch(
        self,
        char_ids: torch.Tensor,
        type_ids: torch.Tensor,
        mask: torch.Tensor,
        lengths: list[int],
    ) -> list[list[int]]:
        emissions = self._encode(char_ids, type_ids, lengths)
        return self.crf.decode(emissions, mask)


def build_vocab_and_tags(
    train_sents: list[list[str]],
    train_tags: list[list[str]],
    min_freq: int = 1,
) -> tuple[dict[str, int], dict[str, int], list[str]]:
    char_counter = Counter(ch for s in train_sents for ch in s)
    char2id = {"<PAD>": 0, "<UNK>": 1}
    for ch, cnt in sorted(char_counter.items()):
        if cnt >= min_freq:
            char2id[ch] = len(char2id)

    all_tags = sorted({t for seq in train_tags for t in seq})
    if "O" in all_tags:
        all_tags.remove("O")
        all_tags.insert(0, "O")
    tag2id = {t: i for i, t in enumerate(all_tags)}
    return char2id, tag2id, all_tags


@torch.no_grad()
def predict_sentences(
    model: BiLSTMCRF,
    sentences: list[list[str]],
    char2id: dict[str, int],
    id2tag: list[str],
    device: torch.device,
    batch_size: int = 64,
) -> list[list[str]]:
    model.eval()
    dummy_tags = [["O"] * len(s) for s in sentences]
    ds = NERDataset(sentences, dummy_tags, char2id, {"O": 0})
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    preds: list[list[str]] = []
    for char_ids, type_ids, _, mask, lengths in loader:
        char_ids = char_ids.to(device)
        type_ids = type_ids.to(device)
        mask = mask.to(device)
        batch_paths = model.predict_batch(char_ids, type_ids, mask, lengths)
        for path in batch_paths:
            preds.append([id2tag[idx] for idx in path])
    return preds


def run_dataset(dataset: str, device: torch.device, seed: int) -> None:
    set_seed(seed)
    _, splits = load_dataset_splits(dataset)
    train_sents, train_tags = splits["train"]
    dev_sents, dev_tags = splits["dev"]
    test_sents, test_tags = splits["test"]

    # 按数据集规模设置合理的批大小、最大轮次与早停耐心
    presets = {
        "msra": {"batch_size": 64, "max_epochs": 15, "patience": 4, "lr": 2e-3},
        "resume": {"batch_size": 32, "max_epochs": 25, "patience": 6, "lr": 2e-3},
        "weibo": {"batch_size": 32, "max_epochs": 30, "patience": 6, "lr": 2e-3},
    }
    hp = presets.get(dataset, {"batch_size": 32, "max_epochs": 20, "patience": 5, "lr": 2e-3})

    char2id, tag2id, id2tag = build_vocab_and_tags(train_sents, train_tags)
    train_ds = NERDataset(train_sents, train_tags, char2id, tag2id)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(hp["batch_size"]),
        shuffle=True,
        collate_fn=collate_batch,
    )

    model = BiLSTMCRF(vocab_size=len(char2id), num_tags=len(id2tag)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    t_train_start = time.perf_counter()
    for epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for char_ids, type_ids, tag_ids, mask, lengths in train_loader:
            char_ids = char_ids.to(device)
            type_ids = type_ids.to(device)
            tag_ids = tag_ids.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            loss = model(char_ids, type_ids, tag_ids, mask, lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item())

        dev_preds = predict_sentences(model, dev_sents, char2id, id2tag, device, batch_size=64)
        dev_res = evaluate_predictions(dev_tags, dev_preds, model_name="bilstm_dev")
        dev_f1 = float(dev_res["entity_strict"]["micro_f1"])
        scheduler.step(dev_f1)

        improved = dev_f1 > best_dev_f1 + 1e-5
        if improved:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"  [BiLSTM-CRF | {dataset:6s} | ep {epoch:02d}] "
            f"loss={total_loss / len(train_loader):.4f}  dev Micro-F1={dev_f1*100:5.2f}%"
            + (" *" if improved else "")
        )
        if stale_epochs >= int(hp["patience"]):
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t_train_start

    model.load_state_dict(best_state)

    def _infer_fn(sents: list[list[str]]) -> list[list[str]]:
        out = predict_sentences(model, sents, char2id, id2tag, device, batch_size=64)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return out

    preds, infer_sec = measure_inference(_infer_fn, test_sents, warmup_count=16)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )
    param_count = sum(p.numel() for p in model.parameters())

    pred_path, _ = save_prediction_and_meta(
        dataset=dataset,
        model_name="bilstm_crf",
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=train_sec,
        infer_seconds=infer_sec,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        extra_meta={
            "best_epoch": best_epoch,
            "best_dev_micro_f1": round(best_dev_f1, 6),
            "vocab_size": len(char2id),
            "param_count": param_count,
            "peak_vram_mb": peak_vram_mb,
        },
    )
    res = evaluate_predictions(test_tags, preds, model_name="bilstm_crf")
    es = res["entity_strict"]
    print(
        f"[bilstm_crf   | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"非法BIO={res['illegal_bio_transitions']}  best_ep={best_epoch}  train={train_sec:.1f}s  "
        f"VRAM={peak_vram_mb:.0f}MB -> {pred_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 5：PyTorch BiLSTM-CRF")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="计算设备，默认优先使用 cuda",
    )
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg.get("seed", 42))
    device = torch.device(args.device)
    print(f"BiLSTM-CRF 使用设备: {device}")
    for ds in args.datasets:
        run_dataset(ds, device=device, seed=seed)


if __name__ == "__main__":
    main()
