import argparse
import json
from pathlib import Path


PLACEHOLDERS = {
    "NumSamples": "[num samples]",
    "MaxNewTokens": "[max new tokens]",
    "TargetFPR": "[target FPR]",
    "MaxSynonymClusters": "[cluster count]",
    "BestSecurityParameter": "[security parameter]",
    "BestFalsePositiveBits": "[false-positive bits]",
    "BestRepetitionFactor": "[repetition factor]",
    "BestAllowedTestMismatches": "[allowed mismatches]",
    "OursSynonymCleanTPR": "[ours clean TPR]",
    "OursSynonymAttackedTPR": "[ours attacked TPR]",
    "OursSynonymObservedFPR": "[ours FPR]",
    "StandardPRCSynonymCleanTPR": "[standard PRC clean TPR]",
    "StandardPRCSynonymAttackedTPR": "[standard PRC attacked TPR]",
    "StandardPRCSynonymObservedFPR": "[standard PRC FPR]",
    "SemaMarkSynonymCleanTPR": "[SemaMark clean TPR]",
    "SemaMarkSynonymAttackedTPR": "[SemaMark attacked TPR]",
    "SemaMarkSynonymObservedFPR": "[SemaMark FPR]",
}


def _format_percent(value):
    return f"{100.0 * float(value):.1f}\\%"


def _load_json(path):
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser(description="Export benchmark JSON into LaTeX macros.")
    parser.add_argument("--benchmark-summary", type=Path, default=None)
    parser.add_argument("--comparison-summary", type=Path, default=None)
    parser.add_argument("--tuning-summary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("paper/generated_metrics.tex"))
    return parser.parse_args()


def main():
    args = parse_args()
    benchmark = _load_json(args.benchmark_summary)
    comparison = _load_json(args.comparison_summary)
    tuning = _load_json(args.tuning_summary)

    values = dict(PLACEHOLDERS)

    if benchmark is not None:
        values["NumSamples"] = str(benchmark.get("samples", values["NumSamples"]))
        configuration = benchmark.get("configuration", {})
        values["MaxNewTokens"] = str(configuration.get("max_new_tokens", values["MaxNewTokens"]))
        values["TargetFPR"] = str(configuration.get("target_fpr", values["TargetFPR"]))
        values["MaxSynonymClusters"] = str(configuration.get("max_synonym_clusters", values["MaxSynonymClusters"]))

        synonym = benchmark.get("attack_methods", {}).get("synonym")
        if synonym is not None:
            values["OursSynonymCleanTPR"] = _format_percent(synonym["clean_tpr"])
            values["OursSynonymAttackedTPR"] = _format_percent(synonym["attacked_tpr"])
            values["OursSynonymObservedFPR"] = _format_percent(synonym["observed_fpr"])

    if comparison is not None:
        semamark_synonym = comparison.get("semamark", {}).get("synonym") if comparison.get("semamark") else None
        if semamark_synonym is not None:
            values["SemaMarkSynonymCleanTPR"] = _format_percent(semamark_synonym["clean_tpr"])
            values["SemaMarkSynonymAttackedTPR"] = _format_percent(semamark_synonym["attacked_tpr"])
            values["SemaMarkSynonymObservedFPR"] = _format_percent(semamark_synonym["observed_fpr"])

    if tuning is not None and tuning.get("best") is not None:
        best = tuning["best"]
        values["BestSecurityParameter"] = str(best.get("security_parameter", values["BestSecurityParameter"]))
        values["BestFalsePositiveBits"] = str(best.get("false_positive_bits", values["BestFalsePositiveBits"]))
        values["BestRepetitionFactor"] = str(best.get("repetition_factor", values["BestRepetitionFactor"]))
        values["BestAllowedTestMismatches"] = str(best.get("allowed_test_mismatches", values["BestAllowedTestMismatches"]))

    lines = []
    for macro_name, macro_value in values.items():
        lines.append(f"\\newcommand{{\\{macro_name}}}{{{macro_value}}}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
