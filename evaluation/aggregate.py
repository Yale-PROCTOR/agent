#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


class Aggregator:
    def __init__(self, bundle_path, file_pattern, output_prefix):
        self.bundle_path = bundle_path
        self.file_pattern = file_pattern
        self.output_txt = f"{output_prefix}.txt"
        self.output_json = f"{output_prefix}.json"

    def merge_dct(self, target_dct, source_dct):
        """Modify target_dct in place"""
        raise NotImplementedError()

    def aggregate(self):
        dct = {}
        count = 0

        with open(self.output_txt, "wt") as ofp:
            for target_file in self.bundle_path.glob(self.file_pattern):
                with open(target_file, "rt") as ifp:
                    json_dct = json.load(ifp)
                    count += 1

                    ofp.write(f"File: {target_file}\n")
                    ofp.write(json.dumps(json_dct, indent=2) + "\n\n")

                    if not dct:
                        dct = json_dct
                    else:
                        self.merge_dct(dct, json_dct)

        print(f"Processed {count} files in {self.bundle_path}")

        with open(self.output_txt, "at") as fp:
            fp.write("Merged:\n")
            fp.write(json.dumps(dct, indent=2) + "\n")
            print(f"Generated {self.output_txt}")

        with open(self.output_json, "wt") as fp:
            fp.write(json.dumps(dct, indent=2) + "\n")
            print(f"Generated {self.output_json}\n")


class UnsafetyAggregator(Aggregator):
    def __init__(self, bundle_path, file_pattern, output_prefix):
        super().__init__(bundle_path, file_pattern, output_prefix)

    def merge_dct(self, target_dct, source_dct):
        for k, v in source_dct.items():
            target_dct.setdefault(k, 0)
            target_dct[k] += v


class IdiomaticityAggregator(Aggregator):
    def __init__(self, bundle_path, file_pattern, output_prefix):
        super().__init__(bundle_path, file_pattern, output_prefix)

    def merge_dct(self, target_dct, source_dct):
        for k, v in source_dct["cyclomatic_complexity_counts"].items():
            target_ccc = target_dct["cyclomatic_complexity_counts"]
            target_ccc.setdefault(k, 0)
            target_ccc[k] += v

        target_lints = target_dct["lints"]
        source_lints = source_dct["lints"]

        for tool, inner_dct in source_lints.items():
            for level in inner_dct.keys():
                target_lints[tool].setdefault(level, [0, {}])
                target_lints[tool][level][0] += source_lints[tool][level][0]

                for k, v in source_lints[tool][level][1].items():
                    target_lints[tool][level][1].setdefault(k, 0)
                    target_lints[tool][level][1][k] += v


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--json_type",
        type=str,
        required=True,
        choices=("unsafety", "idiomaticity"),
        help="the type of json files to aggregate",
    )

    parser.add_argument(
        "--bundle_path",
        required=True,
        type=Path,
        help="the directory of the bundles, e.g. Public-Tests/B01_organic",
    )

    parser.add_argument(
        "--file_pattern",
        required=True,
        type=str,
        help="the file pattern to search for measurement files",
    )

    parser.add_argument(
        "--out_prefix",
        type=str,
        required=True,
        help="the prefix of the output files without a file extension",
    )

    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()

    inputs = (args.bundle_path, args.file_pattern, args.out_prefix)

    if args.json_type == "unsafety":
        aggregator = UnsafetyAggregator(*inputs)
        aggregator.aggregate()

    elif args.json_type == "idiomaticity":
        aggregator = IdiomaticityAggregator(*inputs)
        aggregator.aggregate()

    else:
        print(f"Unknown json_type: {args.json_type}")
