import argparse
import json
from pathlib import Path

from src.evaluation_suite import build_watermarker, evaluate_ours_records, load_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate watermark detection on generated text.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--input_path", type=Path, default=Path("results/generated.jsonl"))
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--output_path", type=Path, default=Path("results/evaluation_summary.json"))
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
    parser.add_argument("--prc_construction", type=str, choices=["substitution", "frs_approx"], default="substitution")
    parser.add_argument("--security_parameter", type=int, default=6)
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--noise_rate", type=float, default=0.05)
    parser.add_argument("--false_positive_bits", type=int, default=10)
    parser.add_argument("--repetition_factor", type=int, default=5)
    parser.add_argument("--allowed_test_mismatches", type=int, default=1)
    parser.add_argument("--recovery_trials", type=int, default=256)
    parser.add_argument("--match_hamming_radius", type=int, default=0)
    parser.add_argument("--min_agreement_ratio", type=float, default=0.4)
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument(
        "--attack_methods",
        nargs="+",
        choices=["synonym", "token_edit", "random_edit", "scramble", "copy_paste"],
        default=["synonym", "random_edit", "copy_paste"],
    )
    parser.add_argument("--substitution_rate", type=float, default=0.25)
    parser.add_argument("--deletion_rate", type=float, default=0.05)
    parser.add_argument("--insertion_rate", type=float, default=0.05)
    parser.add_argument("--edit_fraction", type=float, default=0.15)
    parser.add_argument("--copy_paste_segment_tokens", type=int, default=12)
    parser.add_argument("--copy_paste_num_insertions", type=int, default=1)
    parser.add_argument("--compute_perplexity", action="store_true")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--prompt_tokens", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    components = build_watermarker(args, create_key=False)
    records = load_jsonl(args.input_path)

    summary = {}
    for attack_method in args.attack_methods:
        summary[attack_method] = evaluate_ours_records(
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

    payload = {
        "samples": len(records),
        "attacks": summary,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
