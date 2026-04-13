import argparse
import json
from pathlib import Path

from src.evaluation_suite import evaluate_ours_records, generate_records, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end text watermark benchmark.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--prompts_path", type=Path, default=None)
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--results_dir", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--prompt_tokens", type=int, default=10)
    parser.add_argument("--model_backend", type=str, choices=["gpt2", "ngram"], default="gpt2")
    parser.add_argument("--hf_model_id", type=str, default="openai-community/gpt2")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--vocab_size", type=int, default=256)
    parser.add_argument("--max_synonym_clusters", type=int, default=32)
    parser.add_argument("--max_candidate_phrases", type=int, default=256)
    parser.add_argument("--min_phrase_words", type=int, default=3)
    parser.add_argument("--max_phrase_words", type=int, default=8)
    parser.add_argument("--cluster_backend", type=str, choices=["embedding", "surface"], default="embedding")
    parser.add_argument(
        "--cluster_embedding_model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--cluster_similarity_threshold", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--prc_construction", type=str, choices=["substitution", "frs_approx", "prc"], default="prc")
    parser.add_argument("--security_parameter", type=int, default=6)
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--noise_rate", type=float, default=0.05)
    parser.add_argument("--false_positive_bits", type=int, default=10)
    parser.add_argument("--repetition_factor", type=int, default=5)
    parser.add_argument("--allowed_test_mismatches", type=int, default=1)
    parser.add_argument("--recovery_trials", type=int, default=256)
    parser.add_argument("--match_hamming_radius", type=int, default=0)
    parser.add_argument("--min_agreement_ratio", type=float, default=0.4)
    parser.add_argument(
        "--attack_methods",
        nargs="+",
        choices=["synonym", "token_edit", "random_edit", "scramble", "copy_paste"],
        default=["synonym", "random_edit", "copy_paste"],
    )
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument("--substitution_rate", type=float, default=0.25)
    parser.add_argument("--deletion_rate", type=float, default=0.05)
    parser.add_argument("--insertion_rate", type=float, default=0.05)
    parser.add_argument("--edit_fraction", type=float, default=0.15)
    parser.add_argument("--copy_paste_segment_tokens", type=int, default=12)
    parser.add_argument("--copy_paste_num_insertions", type=int, default=1)
    parser.add_argument("--compute_perplexity", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    records, components = generate_records(args)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    generated_path = args.results_dir / "generated.jsonl"
    summary_path = args.results_dir / "summary.json"
    write_jsonl(records, generated_path)

    attack_summaries = {}
    for attack_method in args.attack_methods:
        summary = evaluate_ours_records(
            components["watermarker"],
            records,
            attack_method=attack_method,
            target_fpr=args.target_fpr,
            attack_vocabulary=components["attack_vocabulary"],
            synonym_clusters=components["synonym_clusters"],
            substitution_rate=args.substitution_rate,
            deletion_rate=args.deletion_rate,
            insertion_rate=args.insertion_rate,
            edit_fraction=args.edit_fraction,
            copy_paste_segment_tokens=args.copy_paste_segment_tokens,
            copy_paste_num_insertions=args.copy_paste_num_insertions,
            compute_perplexity=args.compute_perplexity,
        )
        detail_path = args.results_dir / f"{attack_method}_details.jsonl"
        write_jsonl(summary.pop("per_sample"), detail_path)
        summary["detail_path"] = str(detail_path)
        attack_summaries[attack_method] = summary

    summary = {
        "samples": len(records),
        "generated_path": str(generated_path),
        "attack_methods": attack_summaries,
        "configuration": {
            "model_backend": args.model_backend,
            "hf_model_id": args.hf_model_id,
            "cluster_backend": args.cluster_backend,
            "prc_construction": args.prc_construction,
            "security_parameter": args.security_parameter,
            "false_positive_bits": args.false_positive_bits,
            "repetition_factor": args.repetition_factor,
            "allowed_test_mismatches": args.allowed_test_mismatches,
            "max_synonym_clusters": args.max_synonym_clusters,
            "max_new_tokens": args.max_new_tokens,
            "target_fpr": args.target_fpr,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
