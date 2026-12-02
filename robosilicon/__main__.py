"""Robotic policy inference workflow entry points."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/reference"))
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("generate")
    dataset.add_argument("--train-episodes", type=int, default=2200)
    trainer = commands.add_parser("train")
    trainer.add_argument("--epochs", type=int, default=100)
    trainer.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    trainer.add_argument("--resume", action="store_true")
    commands.add_parser("calibrate")
    commands.add_parser("evaluate")
    commands.add_parser("demonstrate")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--iterations", type=int, default=1000)
    bench.add_argument("--cpu-only", action="store_true")
    commands.add_parser("verify")
    synth = commands.add_parser("synthesize")
    synth.add_argument("--freq", type=float, default=50)
    commands.add_parser("export")
    args = parser.parse_args()

    if args.command == "generate":
        from .data import generate

        generate(args.run / "data", args.train_episodes)
    elif args.command == "train":
        from .train import train

        train(args.run, args.epochs, args.device, args.resume)
    elif args.command == "calibrate":
        from .fixed import calibrate

        calibrate(args.run)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args.run)
    elif args.command == "demonstrate":
        from .media import demonstrate

        demonstrate(args.run)
    elif args.command == "benchmark":
        from .benchmark import benchmark

        benchmark(args.run, args.iterations, args.cpu_only)
    elif args.command == "verify":
        from .hardware import verify

        verify(args.run)
    elif args.command == "synthesize":
        from .hardware import synthesize

        synthesize(args.run, args.freq)
    elif args.command == "export":
        from .report import export

        export(args.run)


if __name__ == "__main__":
    main()
