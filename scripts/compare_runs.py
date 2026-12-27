"""Compare measured TitanTrain training windows with matched workloads."""

import argparse
import json
import math
from pathlib import Path


def compare(reports: list[dict]) -> dict:
    if len(reports) < 2:
        raise ValueError("supply a baseline followed by one or more training reports")
    first = reports[0]
    result = []
    for report in reports:
        if report.get("suite") != "training" or report.get("type") != "measured":
            raise ValueError("expected bench training reports")
        for field in (
            "workload_sha256",
            "source_sha256",
            "valid_tokens",
            "device",
            "precision",
            "global_batch",
            "warmup",
            "repeats",
        ):
            if report[field] is None or report[field] != first[field]:
                raise ValueError(f"unmatched {field}")
        if report["hardware"]["torch"] != first["hardware"]["torch"]:
            raise ValueError("unmatched PyTorch builds")
        if report["warmup_overflows"] or report["overflows"]:
            raise ValueError("cannot compare skipped optimizer updates")
        rate = report["tokens_per_second"]
        if rate <= 0 or not math.isfinite(rate):
            raise ValueError("invalid training rate")
        if report["repeats"] != len(report["samples"]):
            raise ValueError("incomplete training window")
        differences = []
        for base, sample in zip(first["samples"], report["samples"], strict=True):
            if any(base[k] != sample[k] for k in ("step", "updates", "valid_tokens")):
                raise ValueError("different update or sample schedule")
            if sample["skipped"] or sample["loss"] is None or not math.isfinite(sample["loss"]):
                raise ValueError("invalid training sample")
            differences.append(abs(base["loss"] - sample["loss"]))
        ratio = rate / first["tokens_per_second"]
        result.append(
            {
                "world_size": report["world_size"],
                "dp": report["dp"],
                "tp": report["tp"],
                "pp": report["pp"],
                "zero": report["zero"],
                "micro_batch": report["micro_batch"],
                **({"execution": report["execution"]} if "execution" in report else {}),
                "tokens_per_second": rate,
                "throughput_ratio": ratio,
                "relative_efficiency": ratio * first["world_size"] / report["world_size"],
                "max_loss_difference": max(differences),
            }
        )
    return {
        "type": "measured_comparison",
        "workload_sha256": first["workload_sha256"],
        "global_batch": first["global_batch"],
        "valid_tokens": first["valid_tokens"],
        "samples": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        data = compare([json.loads(path.read_bytes()) for path in args.reports])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
