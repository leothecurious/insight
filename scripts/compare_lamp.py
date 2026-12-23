"""Compare two development lamp measurement records."""

import argparse
import json

from insight.metrics.lamp import compare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coupled")
    parser.add_argument("replay")
    parser.add_argument("output")
    args = parser.parse_args()
    with open(args.coupled) as f:
        coupled = json.load(f)
    with open(args.replay) as f:
        replay = json.load(f)
    write_json(
        args.output,
        {"coupled": args.coupled, "replay": args.replay, "summary": compare(coupled, replay)},
    )


if __name__ == "__main__":
    main()
