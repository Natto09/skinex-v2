"""Training loop: multi-GPU (torchrun), bf16, EMA, checkpoint every epoch, auto-resume,
warm-start from the champion, early stopping, and predictions saved at the end."""
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
from timm.utils import ModelEmaV3
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from skinex.data.dataset import (BalancedSampler, SkinDataset, balanced_subsample, class_weights,
                                 eval_transform, load_split, select, train_transform)
from skinex.data.taxonomy import CLASSES
from skinex.models.factory import create_model, data_stats, load_checkpoint_weights
from skinex.training.config import TrainConfig
from skinex.training.metrics import compute_metrics, preds_to_frame, selection_score, summary_table

PARTS_TO_PREDICT = ["val", "test", "external_test"]


# ----------------------------------------------------------------------------- setup
def _dist_info():
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        if not dist.is_initialized():
            # long timeout: rank 0 alone runs validation / final TTA predictions meanwhile
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                    timeout=timedelta(hours=3))
        return dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    return 0, 1, 0


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _autocast(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return torch.autocast("cpu", enabled=False)


def _unwrap(m):
    return m.module if isinstance(m, DDP) else m


def _fits_without_checkpointing(model, cfg: TrainConfig, device, fmt):
    """One forward + backward of a full batch without gradient checkpointing. Fits if the
    peak plus AdamW moments and the EMA copy (3 x fp32 weights) stays under 85% of the GPU.
    Returns (fits, peak bytes or None on out-of-memory)."""
    model.backbone.set_grad_checkpointing(False)
    model.eval()   # no BatchNorm statistic updates from the random probe batch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    peak = None
    try:
        x = torch.randn(cfg.batch_size, 3, cfg.img_size, cfg.img_size, device=device)
        with _autocast(device):
            loss = sum(v.float().mean() for v in model(x.contiguous(memory_format=fmt)).values())
        loss.backward()
        peak = torch.cuda.max_memory_allocated(device)
    except torch.cuda.OutOfMemoryError:
        pass
    model.zero_grad(set_to_none=True)
    x = loss = None
    torch.cuda.empty_cache()
    extra = 3 * sum(p.numel() * 4 for p in model.parameters())
    total = torch.cuda.get_device_properties(device).total_memory
    return peak is not None and peak + extra < 0.85 * total, peak


# ----------------------------------------------------------------------------- predict
HEAD_ACT = {"cls": lambda t: torch.softmax(t, 1), "ovr": torch.sigmoid, "mal": torch.sigmoid,
            "attr": torch.sigmoid}


@torch.no_grad()
def predict(model, loader, device, tta: List[str], beat=None) -> Dict[str, np.ndarray]:
    """TTA-averaged outputs of every head: cls (N,10) ovr (N,10) mal (N,) attr (N,5).
    beat: optional callable run every 20 batches (heartbeat for the stall watchdog)."""
    model.eval()
    out: Dict[str, list] = {k: [] for k in HEAD_ACT}
    for b, (x, *_) in enumerate(loader):
        if beat is not None and b % 20 == 0:
            beat()
        x = x.to(device, non_blocking=True)
        acc: Dict[str, torch.Tensor] = {}
        for view in tta:
            xv = {"none": x, "hflip": x.flip(3), "vflip": x.flip(2), "hvflip": x.flip(2).flip(3)}[view]
            with _autocast(device):
                o = model(xv)
            for k, act in HEAD_ACT.items():
                acc[k] = acc.get(k, 0) + act(o[k].float())
        for k in HEAD_ACT:
            out[k].append((acc[k] / len(tta)).cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in out.items()}


def save_predictions(cfg: TrainConfig, model, df_all, root: Path, run: Path, device, mean,
                     std, beat=None) -> Dict:
    """Write preds_<part>.csv + metrics_<part>.json for val / test / external_test."""
    results = {}
    tf = eval_transform(cfg.img_size, mean, std)
    for part in PARTS_TO_PREDICT:
        df = select(df_all, part, cfg.val_fold)
        if df.empty:
            continue
        loader = DataLoader(SkinDataset(df, root, tf), batch_size=cfg.batch_size * 2,
                            num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
        heads = predict(model, loader, device, cfg.tta, beat)
        preds_to_frame(df, heads["cls"], heads).to_csv(run / f"preds_{part}.csv", index=False)
        # a pair expert predicts every image (the stack needs that) but is scored on its pair
        own = df.label.isin(cfg.train_classes).to_numpy() if cfg.train_classes else np.ones(len(df), bool)
        m = compute_metrics(df.y.values[own], heads["cls"][own], df.skin_group.values[own])
        (run / f"metrics_{part}.json").write_text(json.dumps(m, indent=1))
        results[part] = m
    return results


# ----------------------------------------------------------------------------- loss
def make_loss(cfg: TrainConfig, weights: torch.Tensor):
    """Main 10-way loss + the extra heads. Weak-label images (y = -1) only train the
    malignant head. Every head is always in the graph (weight may be 0) so DDP never
    sees unused parameters, and a batch of only weak images gives a finite loss."""
    ce = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing,
                                   reduction="none")
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss_fn(out: Dict[str, torch.Tensor], y, mal, a, am) -> torch.Tensor:
        known = (y >= 0).float()
        yk = y.clamp(min=0)
        # per-sample CE already carries the class weight; dividing by the summed weights
        # of the known samples is what CrossEntropyLoss(weight=...) does for "mean"
        cls = (ce(out["cls"], yk) * known).sum() / (weights[yk] * known).sum().clamp(min=1e-6)
        onehot = torch.nn.functional.one_hot(yk, len(CLASSES)).float()
        ovr = (bce(out["ovr"], onehot, reduction="none").mean(1) * known).sum() / known.sum().clamp(min=1)
        attr = (bce(out["attr"], a, reduction="none") * am).sum() / am.sum().clamp(min=1)
        return (cls + cfg.loss_ovr * ovr + cfg.loss_mal * bce(out["mal"], mal)
                + cfg.loss_attr * attr)

    return loss_fn


# ----------------------------------------------------------------------------- train
def train(cfg: TrainConfig, root: Path, fresh: bool = False) -> Dict:
    rank, world, local = _dist_info()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and cfg.require_gpu:
        raise RuntimeError(
            f"no usable GPU: torch {torch.__version__} (built for CUDA {torch.version.cuda}) "
            "reports torch.cuda.is_available() == False. Check nvidia-smi and install a torch "
            "build that matches the driver's CUDA version; use --set require_gpu=false only "
            "for a deliberate CPU run.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True   # fixed image size -> pick the fastest kernels
    _seed(cfg.seed + rank)
    main = rank == 0
    run = root / cfg.run_dir
    if main:
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))

    heartbeat = run / "heartbeat"   # touched while working; run_experiments.sh kills a stalled run

    def beat() -> None:
        if main:
            heartbeat.touch()

    def log(msg: str) -> None:
        if main:
            print(msg, flush=True)
            beat()

    # data
    df_all = load_split(cfg.split, root, cfg.weak_labels)
    tr = select(df_all, "train", cfg.val_fold)
    va = select(df_all, "val", cfg.val_fold)
    if cfg.train_classes:  # pair expert: learn / select only on its classes
        tr = tr[tr.label.isin(cfg.train_classes)].reset_index(drop=True)
        va = va[va.label.isin(cfg.train_classes)].reset_index(drop=True)
        log(f"pair expert for {cfg.train_classes}")
    if cfg.max_train_images and len(tr) > cfg.max_train_images:
        tr = balanced_subsample(tr, cfg.max_train_images, cfg.seed, cfg.subsample_keep_skin)
        log(f"balanced subsample: {tr.skin_group.value_counts().to_dict()}")
    log(f"train {len(tr):,} (weak-label {int((tr.y < 0).sum()):,}) | val {len(va):,} | "
        f"world {world} | device {device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    # model
    model = create_model(cfg.model, cfg.pretrained, cfg.drop_path, cfg.img_size,
                         cfg.grad_checkpointing)
    mean, std = data_stats(model)
    last, best = run / "last.pt", run / "best.pt"
    resume = last.exists() and not fresh
    if cfg.init_from and not resume:
        for note in load_checkpoint_weights(model, str(root / cfg.init_from)):
            log(f"warm-start: {note}")
        log(f"warm-started from {cfg.init_from}")
    model.to(device)
    fmt = torch.channels_last if cfg.channels_last and device.type == "cuda" else torch.contiguous_format
    model.to(memory_format=fmt)
    if cfg.grad_checkpointing and cfg.auto_checkpointing and device.type == "cuda" and world == 1:
        fits, peak = _fits_without_checkpointing(model, cfg, device, fmt)
        model.backbone.set_grad_checkpointing(not fits)
        log(f"gradient checkpointing {'off' if fits else 'on'} "
            f"(probe without it: {'out of memory' if peak is None else f'{peak / 2**30:.1f} GB'})")
    ema = ModelEmaV3(model, decay=cfg.ema_decay)
    ddp_model = DDP(model, device_ids=[local] if device.type == "cuda" else None) if world > 1 else model

    train_ds = SkinDataset(tr, root, train_transform(cfg.img_size, mean, std))
    if cfg.balanced_sampling > 0:
        sampler = BalancedSampler(tr.y.values, cfg.balanced_sampling, rank, world, cfg.seed)
        log(f"balanced sampling (power {cfg.balanced_sampling}): {len(sampler):,} draws per epoch")
    else:
        sampler = DistributedSampler(train_ds, shuffle=True, seed=cfg.seed) if world > 1 else None
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=sampler is None,
                          sampler=sampler, num_workers=cfg.num_workers, drop_last=True,
                          pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)
    val_dl = DataLoader(SkinDataset(va, root, eval_transform(cfg.img_size, mean, std)),
                        batch_size=cfg.batch_size * 2, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda")
    if len(train_dl) == 0:
        raise ValueError("training set smaller than one batch — lower batch_size")

    weights = class_weights(tr.y.values, cfg.class_weight_power, device=device)
    log("class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(CLASSES, weights.tolist())))
    loss_fn = make_loss(cfg, weights)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    accum = cfg.grad_accum * cfg.accum_scale
    steps_per_epoch = math.ceil(len(train_dl) / accum)
    total = steps_per_epoch * cfg.epochs
    warm = int(steps_per_epoch * cfg.warmup_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    start, best_score, bad_epochs = 0, -1.0, 0
    if resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best_score, bad_epochs = ck["epoch"] + 1, ck["best_score"], ck["bad_epochs"]
        log(f"resumed from epoch {start} (best val score {best_score:.4f})")

    history = run / "history.jsonl"
    for epoch in range(start, cfg.epochs):
        if bad_epochs >= cfg.patience:
            log(f"early stop: no improvement for {cfg.patience} epochs")
            break
        t0 = time.time()
        ddp_model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        running, n_seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_dl):
            if cfg.log_every and step % cfg.log_every == 0 and step:
                rate = step / (time.time() - t0)
                log(f"  epoch {epoch} step {step}/{len(train_dl)}  {rate:.2f} it/s  "
                    f"loss {running / max(1, n_seen):.4f}  "
                    f"ETA {(len(train_dl) - step) / rate / 60:.0f} min")
            x, y, mal, a, am = (t.to(device, non_blocking=True) for t in batch)
            x = x.contiguous(memory_format=fmt)
            sync = (step + 1) % accum == 0 or step + 1 == len(train_dl)
            # only all-reduce gradients on the micro-step that updates the weights
            ctx = ddp_model.no_sync() if world > 1 and not sync else contextlib.nullcontext()
            with ctx:
                with _autocast(device):
                    out = {k: v.float() for k, v in ddp_model(x).items()}
                    loss = loss_fn(out, y, mal, a, am) / accum
                loss.backward()
            if sync:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)
            running += loss.item() * accum * len(y)
            n_seen += len(y)

        # validation on rank 0 with the EMA weights (the ones we keep)
        score = None
        if main:
            probs = predict(ema.module, val_dl, device, ["none"], beat)["cls"]
            m = compute_metrics(va.y.values, probs, va.skin_group.values)
            score = selection_score(m)
            improved = score > best_score
            if improved:
                best_score, bad_epochs = score, 0
            else:
                bad_epochs += 1
            rec = {"epoch": epoch, "train_loss": running / max(1, n_seen), "val_score": score,
                   "val_balanced_acc": m["balanced_accuracy"],
                   "val_malignant_sens": m["malignant"]["sensitivity"],
                   "lr": sched.get_last_lr()[0], "minutes": (time.time() - t0) / 60}
            with history.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"epoch {epoch:3d}  loss {rec['train_loss']:.4f}  val bal-acc "
                f"{100 * (m['balanced_accuracy'] or 0):.1f}%  mal-sens "
                f"{100 * (m['malignant']['sensitivity'] or 0):.1f}%  score {score:.4f}"
                f"{'  *best*' if improved else ''}  ({rec['minutes']:.1f} min)")
            ck = {"model": model.state_dict(), "ema": ema.module.state_dict(),
                  "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                  "epoch": epoch, "best_score": best_score, "bad_epochs": bad_epochs,
                  "config": cfg.to_dict(), "classes": CLASSES}
            torch.save(ck, run / "last.tmp")
            os.replace(run / "last.tmp", last)
            if improved:
                torch.save({"ema": ema.module.state_dict(), "config": cfg.to_dict(),
                            "classes": CLASSES, "epoch": epoch, "val_score": score}, best)
        if world > 1:  # share early-stop state so every rank stops together
            t = torch.tensor([bad_epochs], device=device)
            dist.broadcast(t, 0)
            bad_epochs = int(t.item())

    results = {}
    if main:
        log("predicting val / test / external with the best checkpoint (TTA) ...")
        final = create_model(cfg.model, False, 0.0, cfg.img_size).to(device)
        final.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["ema"])
        results = save_predictions(cfg, final, df_all, root, run, device, mean, std, beat)
        for part, m in results.items():
            log(f"\n### {part}\n{summary_table(m)}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return results
