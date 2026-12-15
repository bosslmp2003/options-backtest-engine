"""python -m optbt demo [--seeds N] [--out DIR] [--name NAME]"""
import argparse

from .demo import main

parser = argparse.ArgumentParser(prog="optbt", description="Options backtest engine")
commands = parser.add_subparsers(dest="command", required=True)
demo = commands.add_parser("demo", help="run the toy strategy on synthetic markets")
demo.add_argument("--seeds", type=int, default=300, help="number of independent markets")
demo.add_argument("--out", default=None, help="folder to write the run into (optional)")
demo.add_argument("--name", default="demo", help="name of the run folder, never overwritten")
args = parser.parse_args()
main(args.seeds, args.out, args.name)
