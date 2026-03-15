import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import random
import argparse
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

from qwen_vl_utils import process_vision_info


class ListDatasetDPO(TorchDataset):
    def __init__(self, records: List[Dict]):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, idx):
        return self.records[idx]


def resolve_image_path(img_path: str, img_root: str) -> str:
    if not img_path:
        return img_path
    if os.path.isabs(img_path):
        return os.path.normpath(img_path)
    return os.path.normpath(os.path.join(img_root, img_path.lstrip('/\\')))


def freeze_vision_tower(model: torch.nn.Module) -> int:
    frozen = 0
    for name, param in model.named_parameters():
        lname = name.lower()
        if any(k in lname for k in ["visual", "vision", "vit", "patch_embed", "merger"]):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen += param.numel()
    return frozen


def build_instruction(processor, img_path: str, img_root: str,
                      txt_prefix: str = "COCO Yes:", resize_h: int = 280, resize_w: int = 280) -> Dict[str, torch.Tensor]:
    full_img = resolve_image_path(img_path, img_root)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": full_img, "resized_height": resize_h, "resized_width": resize_w},
            {"type": "text", "text": txt_prefix},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    out = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor) and v.dim() > 0 and v.size(0) == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


def _extract_triplet(item: Dict):
    conv = item.get("conversations", [])
    img_path, y_pos, y_neg = None, None, None
    for turn in conv:
        if turn.get("from") == "user":
            v = turn.get("value", "")
            if "<|vision_start|>" in v and "<|vision_end|>" in v:
                try:
                    img_path = v.split("<|vision_start|>")[1].split("<|vision_end|>")[0]
                except Exception:
                    img_path = None
        elif turn.get("from") == "assistant" and y_pos is None:
            y_pos = turn.get("value", "")
        elif turn.get("from") == "gentle_negative" and y_neg is None:
            y_neg = turn.get("value", "")
    return img_path, y_pos, y_neg


def split_stage_data(data: List[Dict], stage: str, stage1_ratio: float, seed: int) -> List[Dict]:
    if not (0.0 < stage1_ratio < 1.0):
        return data
    idxs = list(range(len(data)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    cut = int(round(len(idxs) * stage1_ratio))
    chosen = idxs[:cut] if stage == "stage1" else idxs[cut:]
    chosen_set = set(chosen)
    return [item for i, item in enumerate(data) if i in chosen_set]


def load_dpo_dataset(gentle_json: str, processor, img_root: str,
                     resize_h: int = 280, resize_w: int = 280,
                     stage1_ratio: float = 0.75, split_seed: int = 123) -> TorchDataset:
    with open(gentle_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    data = split_stage_data(data, stage="stage2", stage1_ratio=stage1_ratio, seed=split_seed)

    records: List[Dict] = []
    for item in tqdm(data, desc="Building CW-DPO dataset"):
        img_path, y_pos, y_neg = _extract_triplet(item)
        if img_path is None or y_pos is None or not y_neg:
            continue

        inst = build_instruction(processor, img_path, img_root, resize_h=resize_h, resize_w=resize_w)
        rec = {
            "input_ids": inst["input_ids"],
            "attention_mask": inst["attention_mask"],
            "pixel_values": inst["pixel_values"],
            "image_grid_thw": inst["image_grid_thw"].squeeze(0) if inst["image_grid_thw"].dim() == 3 else inst["image_grid_thw"],
            "y_pos_text": y_pos,
            "y_neg_text": y_neg,
            "img_rel_path": img_path,
        }
        records.append(rec)
    return ListDatasetDPO(records)


class DPOCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def _to_tensor(self, x, dtype=None):
        if isinstance(x, torch.Tensor):
            return x.to(dtype=dtype) if dtype is not None else x
        return torch.tensor(x, dtype=dtype)

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        feats_t = []
        for f in features:
            tf = {
                "input_ids": self._to_tensor(f["input_ids"], dtype=torch.long),
                "attention_mask": self._to_tensor(f["attention_mask"], dtype=torch.bool),
                "pixel_values": self._to_tensor(f["pixel_values"], dtype=torch.float32),
                "image_grid_thw": self._to_tensor(f["image_grid_thw"], dtype=torch.long),
            }
            tf["y_pos_text"] = f["y_pos_text"]
            tf["y_neg_text"] = f["y_neg_text"]
            tf["img_rel_path"] = f.get("img_rel_path", "")
            feats_t.append(tf)

        max_len = max(tf["input_ids"].size(0) for tf in feats_t)
        bs = len(feats_t)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.bool)
        for i, tf in enumerate(feats_t):
            L = tf["input_ids"].size(0)
            input_ids[i, :L] = tf["input_ids"]
            attention_mask[i, :L] = tf["attention_mask"]

        pixel_values = torch.stack([tf["pixel_values"] for tf in feats_t], dim=0)
        image_grid_thw = torch.stack([tf["image_grid_thw"] for tf in feats_t], dim=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "y_pos_texts": [tf["y_pos_text"] for tf in feats_t],
            "y_neg_texts": [tf["y_neg_text"] for tf in feats_t],
            "img_rel_paths": [tf["img_rel_path"] for tf in feats_t],
        }


def seq_avg_logprob_for_texts(model, tokenizer, inst_ids, inst_attn, pixel_values, image_grid_thw,
                              target_texts: List[str], max_len: int = 2048) -> torch.Tensor:
    device = inst_ids.device
    B = inst_ids.size(0)
    tok = tokenizer(list(target_texts), add_special_tokens=False)["input_ids"]
    Lp = inst_attn.long().sum(dim=1)
    T = torch.tensor([len(x) for x in tok], device=device, dtype=torch.long)
    total_len = torch.clamp(Lp + T, max=max_len)
    Lmax = int(total_len.max().item()) if total_len.numel() > 0 else int(Lp.max().item())

    pad_id = tokenizer.pad_token_id
    x_ids = torch.full((B, Lmax), pad_id, dtype=torch.long, device=device)
    x_mask = torch.zeros((B, Lmax), dtype=torch.bool, device=device)
    batch_idx_list, prev_pos_list, tok_idx_list = [], [], []

    for i in range(B):
        Lp_i = int(Lp[i].item())
        tgt = torch.tensor(tok[i], dtype=torch.long, device=device)
        avail = min(Lp_i + tgt.numel(), Lmax)
        Lp_use = min(Lp_i, avail)
        T_use = max(0, avail - Lp_use)

        if Lp_use > 0:
            x_ids[i, :Lp_use] = inst_ids[i, :Lp_use]
            x_mask[i, :Lp_use] = inst_attn[i, :Lp_use]
        if T_use > 0:
            x_ids[i, Lp_use:Lp_use + T_use] = tgt[:T_use]
            x_mask[i, Lp_use:Lp_use + T_use] = True

            prev_pos = torch.arange(Lp_use - 1, Lp_use - 1 + T_use, device=device, dtype=torch.long)
            batch_idx_list.append(torch.full((T_use,), i, device=device, dtype=torch.long))
            prev_pos_list.append(prev_pos)
            tok_idx_list.append(tgt[:T_use])

    if not batch_idx_list:
        return torch.zeros(B, device=device)

    batch_idx = torch.cat(batch_idx_list)
    prev_pos = torch.cat(prev_pos_list)
    tok_idx = torch.cat(tok_idx_list)

    out = model(input_ids=x_ids, attention_mask=x_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    log_probs = F.log_softmax(out.logits.float(), dim=-1)
    selected = log_probs[batch_idx, prev_pos, tok_idx]

    sum_logp = torch.zeros(B, device=device, dtype=selected.dtype)
    ntoks = torch.zeros(B, device=device, dtype=torch.long)
    sum_logp.scatter_add_(0, batch_idx, selected)
    ntoks.scatter_add_(0, batch_idx, torch.ones_like(batch_idx, dtype=torch.long))
    return sum_logp / ntoks.clamp_min(1)


class DpoLearningDynamicsCallback(TrainerCallback):
    def __init__(self, trainer: Trainer, observer_ds: TorchDataset, collator: DPOCollator,
                 text_tokenizer, sample_size: int = 8, log_every_steps: int = 20):
        self.trainer = trainer
        self.observer_ds = observer_ds
        self.collator = collator
        self.text_tokenizer = text_tokenizer
        self.sample_size = sample_size
        self.log_every_steps = log_every_steps
        self.rng = random.Random(123)
        self.prev_stats = None

    @torch.no_grad()
    def _snapshot(self, batch: Dict[str, torch.Tensor]):
        model = self.trainer.model
        ref_model = self.trainer.ref_model
        device = next(model.parameters()).device
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        pos_cur = seq_avg_logprob_for_texts(model, self.text_tokenizer, batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"], batch["y_pos_texts"])
        neg_cur = seq_avg_logprob_for_texts(model, self.text_tokenizer, batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"], batch["y_neg_texts"])
        pos_ref = seq_avg_logprob_for_texts(ref_model, self.text_tokenizer, batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"], batch["y_pos_texts"])
        neg_ref = seq_avg_logprob_for_texts(ref_model, self.text_tokenizer, batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"], batch["y_neg_texts"])
        return {"delta_pos": pos_cur - pos_ref, "delta_neg": neg_cur - neg_ref, "neg_avg": neg_cur}

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step % self.log_every_steps != 0:
            return
        idxs = self.rng.sample(range(len(self.observer_ds)), k=min(self.sample_size, len(self.observer_ds)))
        feats = [self.observer_ds[i] for i in idxs]
        self.prev_stats = self._snapshot(self.collator(feats))

    def on_step_end(self, args, state, control, **kwargs):
        if self.prev_stats is None:
            return
        idxs = self.rng.sample(range(len(self.observer_ds)), k=min(self.sample_size, len(self.observer_ds)))
        feats = [self.observer_ds[i] for i in idxs]
        curr = self._snapshot(self.collator(feats))
        self.trainer.log({
            "ld/delta_pos_mean": float(curr["delta_pos"].mean().item()),
            "ld/delta_neg_mean": float(curr["delta_neg"].mean().item()),
            "ld/neg_avg_logp_mean": float(curr["neg_avg"].mean().item()),
        })
        self.prev_stats = None


class CWDPOTrainer(Trainer):
    def __init__(self, *args, text_tokenizer, ref_model, beta: float = 0.1,
                 cooling_floor_logp: float = -3.0, cooling_tau: float = 1.0, max_len: int = 2048, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_tokenizer = text_tokenizer
        self.ref_model = ref_model
        self.beta = beta
        self.cooling_floor_logp = cooling_floor_logp
        self.cooling_tau = cooling_tau
        self.max_len = max_len

    def _cooling_weight(self, avg_logp_neg: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((avg_logp_neg - self.cooling_floor_logp) / self.cooling_tau)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        inst_ids = inputs["input_ids"]
        inst_attn = inputs["attention_mask"]
        pix = inputs["pixel_values"]
        thw = inputs["image_grid_thw"]
        y_pos_texts = inputs["y_pos_texts"]
        y_neg_texts = inputs["y_neg_texts"]

        pos_avg_cur = seq_avg_logprob_for_texts(model, self.text_tokenizer, inst_ids, inst_attn, pix, thw, y_pos_texts, self.max_len)
        neg_avg_cur = seq_avg_logprob_for_texts(model, self.text_tokenizer, inst_ids, inst_attn, pix, thw, y_neg_texts, self.max_len)

        with torch.no_grad():
            pos_avg_ref = seq_avg_logprob_for_texts(self.ref_model, self.text_tokenizer, inst_ids, inst_attn, pix, thw, y_pos_texts, self.max_len)
            neg_avg_ref = seq_avg_logprob_for_texts(self.ref_model, self.text_tokenizer, inst_ids, inst_attn, pix, thw, y_neg_texts, self.max_len)

        delta_pos = pos_avg_cur - pos_avg_ref
        delta_neg = neg_avg_cur - neg_avg_ref
        w_neg = self._cooling_weight(neg_avg_cur)
        logits = self.beta * (delta_pos - w_neg * delta_neg)
        loss = -F.logsigmoid(logits).mean()

        if return_outputs:
            aux = {
                "delta_pos_mean": delta_pos.mean().detach(),
                "delta_neg_mean": delta_neg.mean().detach(),
                "w_neg_mean": w_neg.mean().detach(),
                "neg_avg_logp_mean": neg_avg_cur.mean().detach(),
            }
            return loss, aux
        return loss


def load_ref_model(pretrained_model: str, ref_path: str, dtype, local_rank: int):
    is_lora = os.path.exists(os.path.join(ref_path, "adapter_config.json"))
    if is_lora:
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            pretrained_model,
            torch_dtype=dtype,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        freeze_vision_tower(base)
        ref_model = PeftModel.from_pretrained(base, ref_path)
    else:
        ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            ref_path,
            torch_dtype=dtype,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        freeze_vision_tower(ref_model)

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    return ref_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model", type=str, default="Qwen/Qwen2.5-VL-72B-Instruct")
    parser.add_argument("--ref_model", type=str, required=True, help="Stage-1 SFT-C checkpoint or LoRA adapter path")
    parser.add_argument("--gentle_json", type=str, required=True)
    parser.add_argument("--img_root", type=str, default=".")
    parser.add_argument("--output_dir", type=str, default="output/Qwen2.5-VL-72B-CW-DPO")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--resize_h", type=int, default=280)
    parser.add_argument("--resize_w", type=int, default=280)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--cooling_floor_logp", type=float, default=-3.0)
    parser.add_argument("--cooling_tau", type=float, default=1.0)
    parser.add_argument("--stage1_ratio", type=float, default=0.75)
    parser.add_argument("--split_seed", type=int, default=123)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_mem", action="store_true", default=False)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    text_tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, trust_remote_code=True)
    if text_tokenizer.pad_token_id is None:
        text_tokenizer.pad_token_id = text_tokenizer.eos_token_id
    processor = AutoProcessor.from_pretrained(args.pretrained_model)

    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.pretrained_model,
        torch_dtype=dtype,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    freeze_vision_tower(base)

    if os.path.exists(os.path.join(args.ref_model, "adapter_config.json")):
        model = PeftModel.from_pretrained(base, args.ref_model, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            inference_mode=False,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
        )
        model = get_peft_model(base, lora_cfg)
        state = torch.load(os.path.join(args.ref_model, "pytorch_model.bin"), map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded ref weights with {len(missing)} missing and {len(unexpected)} unexpected keys")

    ref_model = load_ref_model(args.pretrained_model, args.ref_model, dtype, local_rank)
    ds = load_dpo_dataset(args.gentle_json, processor, args.img_root, args.resize_h, args.resize_w,
                          stage1_ratio=args.stage1_ratio, split_seed=args.split_seed)
    collator = DPOCollator(pad_token_id=text_tokenizer.pad_token_id)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        logging_steps=10,
        save_steps=100,
        remove_unused_columns=False,
        fp16=not use_bf16,
        bf16=use_bf16,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=args.pin_mem,
        ddp_find_unused_parameters=False,
    )

    trainer = CWDPOTrainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=collator,
        text_tokenizer=text_tokenizer,
        ref_model=ref_model,
        beta=args.beta,
        cooling_floor_logp=args.cooling_floor_logp,
        cooling_tau=args.cooling_tau,
        max_len=args.max_len,
    )

    n_obs = min(128, len(ds))
    rng = random.Random(123)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    observer_pool = ListDatasetDPO([ds[i] for i in idxs[:n_obs]])
    trainer.ref_model = ref_model

    ld_cb = DpoLearningDynamicsCallback(
        trainer=trainer,
        observer_ds=observer_pool,
        collator=collator,
        text_tokenizer=text_tokenizer,
        sample_size=min(8, len(observer_pool)),
        log_every_steps=20,
    )
    trainer.add_callback(ld_cb)
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    text_tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
