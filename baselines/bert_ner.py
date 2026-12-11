"""基线 6：中文预训练语言模型微调（RoBERTa-wwm-ext / BERT，字级严格对齐与长句分块）。"""

from __future__ import annotations

import argparse
import copy
import random
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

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


def chunk_and_encode_sentences(
    sentences: list[list[str]],
    tag_seqs: list[list[str]] | None,
    tokenizer: Any,
    tag2id: dict[str, int] | None,
    max_seq_len: int = 256,
) -> list[dict[str, Any]]:
    """逐字编码并将超长句无损切块，确保每个原字严格对应其首个子词位置。"""
    max_body = max_seq_len - 2
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    unk_id = int(tokenizer.unk_token_id)

    samples: list[dict[str, Any]] = []
    for sent_idx, chars in enumerate(sentences):
        tags = tag_seqs[sent_idx] if tag_seqs is not None else None
        # 逐字编码以杜绝跨字符合并，同时保留非中文字符的子词映射
        char_subwords: list[list[int]] = []
        for ch in chars:
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if not ids:
                ids = [unk_id]
            char_subwords.append(ids)

        cur_input_ids: list[int] = [cls_id]
        cur_labels: list[int] = [-100]
        cur_char_indices: list[int] = [-1]

        def _flush_chunk() -> None:
            nonlocal cur_input_ids, cur_labels, cur_char_indices
            if len(cur_input_ids) <= 1:
                return
            cur_input_ids.append(sep_id)
            cur_labels.append(-100)
            cur_char_indices.append(-1)
            samples.append(
                {
                    "sent_idx": sent_idx,
                    "input_ids": cur_input_ids,
                    "labels": cur_labels,
                    "char_indices": cur_char_indices,
                }
            )
            cur_input_ids = [cls_id]
            cur_labels = [-100]
            cur_char_indices = [-1]

        for ch_idx, sub_ids in enumerate(char_subwords):
            # 极罕见单个非标准字符若拆出超过上限则截断其多余子词
            if len(sub_ids) > max_body:
                sub_ids = sub_ids[:max_body]
            if len(cur_input_ids) - 1 + len(sub_ids) > max_body:
                _flush_chunk()

            first_label = (
                tag2id[tags[ch_idx]]
                if (tags is not None and tag2id is not None)
                else -100
            )
            for sub_pos, sid in enumerate(sub_ids):
                cur_input_ids.append(int(sid))
                if sub_pos == 0:
                    cur_labels.append(first_label)
                    cur_char_indices.append(ch_idx)
                else:
                    cur_labels.append(-100)
                    cur_char_indices.append(-1)

        _flush_chunk()

    return samples


class ChunkedNERDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sent_indices": [x["sent_idx"] for x in batch],
            "char_indices": [x["char_indices"] for x in batch],
        }

    return _collate


@torch.no_grad()
def predict_sentences(
    model: AutoModelForTokenClassification,
    sentences: list[list[str]],
    tokenizer: Any,
    id2tag: list[str],
    device: torch.device,
    max_seq_len: int = 256,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> list[list[str]]:
    model.eval()
    samples = chunk_and_encode_sentences(
        sentences=sentences,
        tag_seqs=None,
        tokenizer=tokenizer,
        tag2id=None,
        max_seq_len=max_seq_len,
    )
    loader = DataLoader(
        ChunkedNERDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(int(tokenizer.pad_token_id)),
    )

    preds = [["O"] * len(s) for s in sentences]
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and use_bf16),
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        pred_ids = logits.argmax(dim=-1).cpu().tolist()

        for sent_idx, ch_indices, seq_preds in zip(
            batch["sent_indices"], batch["char_indices"], pred_ids
        ):
            for pos, ch_idx in enumerate(ch_indices):
                if ch_idx >= 0:
                    preds[sent_idx][ch_idx] = id2tag[seq_preds[pos]]
    return preds


def run_dataset(
    dataset: str,
    model_name_or_path: str,
    short_model_name: str,
    device: torch.device,
    seed: int,
    max_seq_len: int,
) -> None:
    set_seed(seed)
    _, splits = load_dataset_splits(dataset)
    train_sents, train_tags = splits["train"]
    dev_sents, dev_tags = splits["dev"]
    test_sents, test_tags = splits["test"]

    all_tags = sorted({t for seq in train_tags for t in seq})
    if "O" in all_tags:
        all_tags.remove("O")
        all_tags.insert(0, "O")
    tag2id = {t: i for i, t in enumerate(all_tags)}
    id2tag = list(all_tags)

    presets = {
        "msra": {"batch_size": 32, "epochs": 3, "lr": 3e-5},
        "resume": {"batch_size": 32, "epochs": 6, "lr": 3e-5},
        "weibo": {"batch_size": 16, "epochs": 10, "lr": 3e-5},
    }
    hp = presets.get(dataset, {"batch_size": 32, "epochs": 5, "lr": 3e-5})

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(id2tag),
        id2label={i: t for i, t in enumerate(id2tag)},
        label2id=tag2id,
    ).to(device)

    train_samples = chunk_and_encode_sentences(
        sentences=train_sents,
        tag_seqs=train_tags,
        tokenizer=tokenizer,
        tag2id=tag2id,
        max_seq_len=max_seq_len,
    )
    train_loader = DataLoader(
        ChunkedNERDataset(train_samples),
        batch_size=int(hp["batch_size"]),
        shuffle=True,
        collate_fn=make_collate_fn(int(tokenizer.pad_token_id)),
    )

    epochs = int(hp["epochs"])
    total_steps = len(train_loader) * epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias"}
    param_groups = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.01,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=float(hp["lr"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        dev_preds = predict_sentences(
            model=model,
            sentences=dev_sents,
            tokenizer=tokenizer,
            id2tag=id2tag,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=64,
            use_bf16=use_bf16,
        )
        dev_res = evaluate_predictions(dev_tags, dev_preds, model_name="roberta_dev")
        dev_f1 = float(dev_res["entity_strict"]["micro_f1"])
        improved = dev_f1 > best_dev_f1
        if improved:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  [{short_model_name} | {dataset:6s} | ep {epoch:02d}/{epochs:02d}] "
            f"loss={total_loss / len(train_loader):.4f}  dev Micro-F1={dev_f1*100:5.2f}%"
            + (" *" if improved else "")
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t_train_start

    model.load_state_dict(best_state)

    def _infer_fn(sents: list[list[str]]) -> list[list[str]]:
        out = predict_sentences(
            model=model,
            sentences=sents,
            tokenizer=tokenizer,
            id2tag=id2tag,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=64,
            use_bf16=use_bf16,
        )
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
        model_name=short_model_name,
        sentences=test_sents,
        golds=test_tags,
        preds=preds,
        train_seconds=train_sec,
        infer_seconds=infer_sec,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        extra_meta={
            "pretrained_model": model_name_or_path,
            "bf16": use_bf16,
            "max_seq_len": max_seq_len,
            "best_epoch": best_epoch,
            "best_dev_micro_f1": round(best_dev_f1, 6),
            "param_count": param_count,
            "peak_vram_mb": peak_vram_mb,
        },
    )
    res = evaluate_predictions(test_tags, preds, model_name=short_model_name)
    es = res["entity_strict"]
    print(
        f"[{short_model_name:12s} | {dataset:6s}] "
        f"Micro-F1={es['micro_f1']*100:5.2f}%  P={es['precision']*100:5.2f}%  R={es['recall']*100:5.2f}%  "
        f"非法BIO={res['illegal_bio_transitions']}  best_ep={best_epoch}  train={train_sec:.1f}s  "
        f"VRAM={peak_vram_mb:.0f}MB -> {pred_path.name}"
    )

    # 释放当前数据集显存再跑下一个
    del model, optimizer, scheduler, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基线 6：中文 BERT / RoBERTa 序列标注微调")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msra", "resume", "weibo"],
        help="要运行的数据集列表，默认全部三个",
    )
    parser.add_argument(
        "--model-name",
        default="hfl/chinese-roberta-wwm-ext",
        help="HuggingFace 中文预训练模型名称或本地路径",
    )
    parser.add_argument(
        "--short-name",
        default="roberta_zh",
        help="输出预测文件使用的模型短名",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=256,
        help="单块最大序列长度",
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
    print(f"预训练模型微调: {args.model_name} | 设备: {device}")
    for ds in args.datasets:
        run_dataset(
            dataset=ds,
            model_name_or_path=args.model_name,
            short_model_name=args.short_name,
            device=device,
            seed=seed,
            max_seq_len=args.max_seq_len,
        )


if __name__ == "__main__":
    main()
