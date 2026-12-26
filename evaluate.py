"""Evaluate a student or EMA teacher checkpoint on the matching test set."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpl_cb.data import DATASETS, PolypDataset
from dpl_cb.metrics import evaluate
from dpl_cb.model import DPLCBNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=DATASETS, default="Kvasir_SEG")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = DPLCBNet(
        pretrained=False, projector_dim=state["projector.2.weight"].shape[0]
    )
    model.load_state_dict(state)
    root = args.data / args.dataset
    if args.dataset == "Kvasir_SEG" and not root.exists():
        root = args.data / "kvasir_SEG"
    loader = DataLoader(PolypDataset(root / "Test"))
    scores = evaluate(model.to(args.device), loader, args.device, args.predictions)
    for metric, value in scores.items():
        print(f"{metric}: {value:.2f}%")


if __name__ == "__main__":
    main()
