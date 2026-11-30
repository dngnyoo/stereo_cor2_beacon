"""Shared command entry point for saved-volume RET experiments."""
import argparse
import importlib
import sys

COMMANDS = {
    "volume": "run_d8_evidence_volume",
    "ridges": "run_d9_spatiotemporal_ridges",
    "support": "run_d10_motion_evidence",
    "regions": "region_experiment",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=COMMANDS)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv[1:] = args.options
    importlib.import_module(f"experiments.ret_tracking.{COMMANDS[args.experiment]}").main()


if __name__ == "__main__":
    main()
