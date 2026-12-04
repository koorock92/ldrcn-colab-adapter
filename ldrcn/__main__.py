"""Run ``python -m ldrcn`` to inspect the architecture without a dataset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from . import LDRCN, LDRCNConfig, build_network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--config", type=Path, help="JSON experiment options containing network_g")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--width", type=int, default=20)
    args = parser.parse_args()
    if min(args.frames, args.height, args.width) < 1:
        parser.error("frames, height and width must be positive")
    torch.set_num_threads(1)
    if args.config:
        if args.bias:
            parser.error("with --config, set bias in network_g instead of --bias")
        options = json.loads(args.config.read_text(encoding="utf-8"))
        model = build_network(options["network_g"])
    else:
        model = LDRCN(LDRCNConfig(bias=args.bias))
    config = model.config
    model = model.to(args.device).eval()
    print("Config:", asdict(config))
    print(model)
    print("\nParameters by component:")
    for name, module in model.named_children():
        print(f"  {name}: {sum(p.numel() for p in module.parameters()):,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    frames = torch.rand(
        1, args.frames, config.input_channels, args.height, args.width, device=args.device,
    )
    with torch.no_grad():
        sr, state = model.forward_sequence(frames)
    print("Input:", tuple(frames.shape))
    print("SR:", tuple(sr.shape))
    print("Final state:", tuple(state.shape))


if __name__ == "__main__":
    main()
