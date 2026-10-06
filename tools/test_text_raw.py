# -*- coding: utf-8 -*-
"""NanoDet-Text COCO 评测入口 —— **raw 权重版**。

与 tools/test_text.py(复用 tools/test.py)的唯一区别:验证只用 checkpoint 里
model.* 的训练权重,不使用 avg_model.* 的权重平均(EMA)模型。

为什么必须有这个入口(2026-09-22 发现):TrainingTask 在 build 时就把随机初始化的
模型 deepcopy 成 avg_model,而 schedule.load_model 热启动权重只装进 task.model
(tools/train.py:121)——EMA 从未吃到热启动权重,decay 0.9999 下训练 1 epoch 后
仍混有 ~23% 随机参数,足以把一个 mAP 正常的检测器毁成 mAP=0。而 task 的
validation/predict 在配置了 weight_averager 时一律走 avg_model,因此训练器
自报的 COCO mAP 与一切走 load_model_weight 的离线评测都在评这个被污染的模型。
此处置 task.weight_averager = None,使验证回退到 raw 模型。

用法(必须在仓库根目录执行):
    python tools/test_text_raw.py --config config/cnclip_vocab_probe_416_s.yml \
        --model workspace/cnclip_vocab_probe/epoch_snapshots/model_epoch2.ckpt
"""

import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse
import datetime

import pytorch_lightning as pl
import torch

import nanodet_text  # noqa: F401  注册 NanoDetText(build_model 补丁,必须先导入)

from nanodet.data.collate import naive_collate  # noqa: E402
from nanodet.data.dataset import build_dataset  # noqa: E402
from nanodet.evaluator import build_evaluator  # noqa: E402
from nanodet.trainer.task import TrainingTask  # noqa: E402
from nanodet.util import (  # noqa: E402
    NanoDetLightningLogger,
    cfg,
    load_config,
    mkdir,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="val")
    parser.add_argument("--config", type=str, help="model config file(.yml) path")
    parser.add_argument("--model", type=str, help="checkpoint file(.ckpt) path")
    return parser.parse_args()


def main(args):
    load_config(cfg, args.config)
    local_rank = -1
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    cfg.defrost()
    timestr = datetime.datetime.now().__format__("%Y%m%d%H%M%S")
    cfg.save_dir = os.path.join(cfg.save_dir, timestr)
    mkdir(local_rank, cfg.save_dir)
    logger = NanoDetLightningLogger(cfg.save_dir)

    assert args.task in ["val", "test"]
    cfg.update({"test_mode": args.task})

    val_dataset = build_dataset(cfg.data.val, args.task)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.device.batchsize_per_gpu,
        shuffle=False,
        num_workers=cfg.device.workers_per_gpu,
        pin_memory=True,
        collate_fn=naive_collate,
        drop_last=False,
    )
    evaluator = build_evaluator(cfg.evaluator, val_dataset)

    task = TrainingTask(cfg, evaluator)

    ckpt = torch.load(args.model, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)
    task.load_state_dict(sd)
    # 强制 raw:把 model.* 重新灌入 task.model,并关掉 EMA 路径
    raw = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    res = task.model.load_state_dict(raw, strict=False)
    print("[raw] model.* 加载 {} 项;unmatched_keys={} unexpected={}".format(
        len(raw), len(res.missing_keys), len(res.unexpected_keys)))
    task.weight_averager = None  # validation/predict 回退 self.model(raw)

    if cfg.device.gpu_ids == -1:
        accelerator, devices = "cpu", None
    else:
        accelerator, devices = "gpu", cfg.device.gpu_ids

    trainer = pl.Trainer(
        default_root_dir=cfg.save_dir,
        accelerator=accelerator,
        devices=devices,
        log_every_n_steps=cfg.log.interval,
        num_sanity_val_steps=0,
        logger=logger,
    )
    logger.info("Starting RAW testing...")
    trainer.test(task, val_dataloader)


if __name__ == "__main__":
    main(parse_args())
