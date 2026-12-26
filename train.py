"""Train DPL-CB on one dataset and one labeling protocol."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dpl_cb.data import DATASETS, PolypDataset, image_files
from dpl_cb.dpl import LongTermPrototypeMemory
from dpl_cb.metrics import evaluate
from dpl_cb.model import DPLCBNet
from dpl_cb.objective import train_step
from dpl_cb.sampler import TwoStreamBatchSampler


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=DATASETS, default="Kvasir_SEG")
    parser.add_argument("--fraction", choices=("1/8", "1/4", "1/2"), default="1/2")
    parser.add_argument(
        "--variant", choices=("Suponly", "I", "II", "III", "IV"), default="IV"
    )
    parser.add_argument("--output", type=Path, help="Directory for one experiment")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=90524)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--warmup", type=int, default=10, help="Epochs before DPL and CB losses"
    )
    parser.add_argument("--subclasses", type=int, default=4)
    parser.add_argument("--projector-dim", type=int, default=256)
    parser.add_argument("--tau-c", type=float, default=0.7)
    parser.add_argument("--tau-h", type=float, default=0.5)
    parser.add_argument("--initial-confidence", type=float, default=0.85)
    parser.add_argument("--threshold-steps", type=int, default=1000)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument("--checkpoint-period", type=int, default=100)
    parser.add_argument("--cg-threshold", type=float, default=0.5)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--lambda-u", type=float, default=1)
    parser.add_argument("--lambda-dpl", type=float, default=0.05)
    parser.add_argument("--lambda-proto", type=float, default=0.2)
    parser.add_argument("--lambda-cb", type=float, default=1)
    parser.add_argument("--lambda-cg", type=float, default=1)
    parser.add_argument("--lambda-kl", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.epochs, args.subclasses, args.projector_dim) < 1 or args.warmup < 0:
        parser.error(
            "Use positive epochs, subclasses, projector dimension and nonnegative warmup."
        )
    if not all(
        0 <= x <= 1 for x in (args.tau_c, args.tau_h, args.cg_threshold, args.ema_decay)
    ):
        parser.error("Thresholds and EMA decay must be in [0,1].")
    return args


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed + 1)
    torch.manual_seed(args.seed + 2)
    torch.cuda.manual_seed_all(args.seed + 3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    root = args.data / args.dataset
    if args.dataset == "Kvasir_SEG" and not root.exists():
        root = args.data / "kvasir_SEG"
    total = len(image_files(root / "Train" / "images"))
    denominator = int(args.fraction.split("/")[1])
    count = round(total / denominator)
    if min(count, total - count) < 2:
        raise ValueError("Need at least two labeled and two unlabeled images.")
    train_data = PolypDataset(root / "Train", True, count, args.seed)
    sampler = TwoStreamBatchSampler(total, count, 2, 2)
    batches = DataLoader(train_data, batch_sampler=sampler, num_workers=args.workers)
    validation = DataLoader(PolypDataset(root / "Valid"), num_workers=args.workers)
    output = (
        args.output or Path("runs") / args.dataset / f"1_{denominator}" / args.variant
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    (output / "labeled.txt").write_text(
        "".join(p.name + "\n" for p, _ in train_data.samples[:count]), encoding="utf-8"
    )
    student = DPLCBNet(
        pretrained=not args.no_pretrained, projector_dim=args.projector_dim
    ).to(args.device)
    teacher = (
        DPLCBNet(pretrained=not args.no_pretrained, projector_dim=args.projector_dim)
        .to(args.device)
        .requires_grad_(False)
    )
    memory = LongTermPrototypeMemory(
        num_prototypes=args.subclasses, dim=args.projector_dim, device=args.device
    )
    optimizer = torch.optim.SGD(
        student.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: 1 - (e / args.epochs) ** 0.9
    )
    best = -1
    step = 0
    for epoch in range(1, args.epochs + 1):
        student.train()
        teacher.train()
        losses = []
        for images, masks, _ in batches:
            losses.append(
                train_step(
                    student,
                    teacher,
                    memory,
                    optimizer,
                    images.to(args.device),
                    masks.to(args.device),
                    epoch,
                    step,
                    args,
                )
            )
            step += 1
        scheduler.step()
        scores = evaluate(student, validation, args.device, validation=True)
        log = dict(
            zip(
                ("total", "sup", "u", "dpl", "cb"), torch.stack(losses).mean(0).tolist()
            )
        )
        print(f"Epoch {epoch}/{args.epochs}", log, scores, flush=True)
        if sum(scores.values()) > best:
            best = sum(scores.values())
            for name, network in (("student", student), ("teacher", teacher)):
                torch.save(network.state_dict(), output / f"{name}.pt")
            (output / "best.json").write_text(
                json.dumps({"epoch": epoch, **scores}, indent=2)
            )

        if args.checkpoint_period > 0 and epoch % args.checkpoint_period == 0:
            torch.save(student.state_dict(), output / f"student_epoch_{epoch}.pt")


if __name__ == "__main__":
    train(parse_args())
