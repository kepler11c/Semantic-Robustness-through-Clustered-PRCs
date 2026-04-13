import argparse
import itertools
import json
from pathlib import Path

from src.evaluation_suite import evaluate_ours_records, generate_records


def _parse_int_list(value):
    return [int(item) for item in value.split(",") if item]


def parse_args():
    parser = argparse.ArgumentParser(description="Grid-search practical PRC parameters.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--prompts_path", type=Path, default=None)
    parser.add_argument("--results_path", type=Path, default=Path("results/prc_tuning.json"))
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--num_samples", type=int, default=12)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--prompt_tokens", type=int, default=10)
    parser.add_argument("--model_backend", type=str, choices=["gpt2", "ngram"], default="ngram")
    parser.add_argument("--hf_model_id", type=str, default="openai-community/gpt2")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--vocab_size", type=int, default=256)
    parser.add_argument("--max_synonym_clusters", type=int, default=32)
    parser.add_argument("--max_candidate_phrases", type=int, default=256)
    parser.add_argument("--min_phrase_words", type=int, default=3)
    parser.add_argument("--max_phrase_words", type=int, default=8)
    parser.add_argument("--cluster_backend", type=str, choices=["embedding", "surface"], default="surface")
    parser.add_argument("--cluster_embedding_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cluster_similarity_threshold", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--prc_construction", type=str, choices=["substitution", "frs_approx"], default="substitution")
    parser.add_argument("--security_parameter_grid", type=_parse_int_list, default=[6, 8, 10])
    parser.add_argument("--false_positive_bits_grid", type=_parse_int_list, default=[8, 10, 12])
    parser.add_argument("--repetition_factor_grid", type=_parse_int_list, default=[3, 5, 7])
    parser.add_argument("--allowed_test_mismatches_grid", type=_parse_int_list, default=[1, 2, 3])
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--noise_rate", type=float, default=0.05)
    parser.add_argument("--recovery_trials", type=int, default=256)
    parser.add_argument("--match_hamming_radius", type=int, default=0)
    parser.add_argument("--min_agreement_ratio", type=float, default=0.4)
    parser.add_argument("--attack_method", type=str, choices=["synonym", "token_edit", "random_edit", "scramble", "copy_paste"], default="synonym")
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument("--substitution_rate", type=float, default=0.25)
    parser.add_argument("--deletion_rate", type=float, default=0.05)
    parser.add_argument("--insertion_rate", type=float, default=0.05)
    parser.add_argument("--edit_fraction", type=float, default=0.15)
    parser.add_argument("--copy_paste_segment_tokens", type=int, default=12)
    parser.add_argument("--copy_paste_num_insertions", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    best = None
    best_tuple = None

    for security_parameter, false_positive_bits, repetition_factor, allowed_test_mismatches in itertools.product(
        args.security_parameter_grid,
        args.false_positive_bits_grid,
        args.repetition_factor_grid,
        args.allowed_test_mismatches_grid,
    ):
        args.security_parameter = security_parameter
        args.false_positive_bits = false_positive_bits
        args.repetition_factor = repetition_factor
        args.allowed_test_mismatches = allowed_test_mismatches
        args.key_path = args.results_path.parent / f"tmp_key_{security_parameter}_{false_positive_bits}_{repetition_factor}_{allowed_test_mismatches}.json"

        records, components = generate_records(args)
        summary = evaluate_ours_records(
            components["watermarker"],
            records,
            attack_method=args.attack_method,
            target_fpr=args.target_fpr,
            attack_vocabulary=components["attack_vocabulary"],
            synonym_clusters=components["synonym_clusters"],
            substitution_rate=args.substitution_rate,
            deletion_rate=args.deletion_rate,
            insertion_rate=args.insertion_rate,
            edit_fraction=args.edit_fraction,
            copy_paste_segment_tokens=args.copy_paste_segment_tokens,
            copy_paste_num_insertions=args.copy_paste_num_insertions,
            compute_perplexity=False,
        )
        row = {
            "security_parameter": security_parameter,
            "false_positive_bits": false_positive_bits,
            "repetition_factor": repetition_factor,
            "allowed_test_mismatches": allowed_test_mismatches,
            "clean_tpr": summary["clean_tpr"],
            "attacked_tpr": summary["attacked_tpr"],
            "observed_fpr": summary["observed_fpr"],
            "threshold": summary["threshold"],
            "avg_bits_per_token": summary["avg_bits_per_token"],
            "avg_prc_blocks_used": summary["avg_prc_blocks_used"],
        }
        rows.append(row)

        score_tuple = (
            round(summary["attacked_tpr"], 6),
            round(summary["clean_tpr"], 6),
            -round(summary["observed_fpr"], 6),
            -repetition_factor,
            -false_positive_bits,
        )
        if best is None or score_tuple > best_tuple:
            best = row
            best_tuple = score_tuple
        if args.key_path.exists():
            args.key_path.unlink()

    payload = {
        "attack_method": args.attack_method,
        "target_fpr": args.target_fpr,
        "best": best,
        "grid_results": rows,
    }
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    args.results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
