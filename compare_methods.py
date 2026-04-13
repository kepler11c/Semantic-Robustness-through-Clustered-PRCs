import argparse
import json
from pathlib import Path

from src.evaluation_suite import evaluate_ours_records, generate_records, write_jsonl
from src.semamark_adapter import (
    run_semamark_evaluation,
    run_semamark_generation,
    summarize_semamark_results,
    write_semamark_attacked_dir,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare the local clustered-PRC watermark against SemaMark.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--prompts_path", type=Path, default=None)
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--results_dir", type=Path, default=Path("results/comparison"))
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
    parser.add_argument("--seed", type=int, default=17)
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

    parser.add_argument("--semamark_dir", type=Path, default=None)
    parser.add_argument("--semamark_input_dir", type=Path, default=None)
    parser.add_argument("--semamark_model_name_or_path", type=str, default="facebook/opt-125m")
    parser.add_argument("--semamark_cl_mlp_model_path", type=Path, default=None)
    parser.add_argument("--semamark_hf_cache_dir", type=Path, default=Path.home() / ".cache" / "huggingface")
    parser.add_argument("--semamark_gamma", type=float, default=0.25)
    parser.add_argument("--semamark_delta", type=float, default=2.0)
    parser.add_argument("--semamark_cl_k", type=int, default=15)
    parser.add_argument("--semamark_cl_discrete_value_number", type=int, default=5)
    parser.add_argument("--semamark_mean_pooling", type=lambda value: value.lower() == "true", default=True)
    parser.add_argument("--semamark_cl_pooling_method", type=str, default="weighted_former_k")
    parser.add_argument("--semamark_flag_kmeans", type=lambda value: value.lower() == "true", default=False)
    parser.add_argument("--semamark_use_gpu", type=lambda value: value.lower() == "true", default=True)
    parser.add_argument("--skip_semamark", action="store_true")
    return parser.parse_args()


def _ensure_semamark_generations(args, results_dir):
    if args.skip_semamark:
        return None
    if args.semamark_dir is None:
        raise SystemExit("Provide --semamark_dir so the adapter can call SemaMark's scripts.")
    if args.semamark_input_dir is not None:
        return Path(args.semamark_input_dir)
    if args.semamark_cl_mlp_model_path is None:
        raise SystemExit(
            "Provide either --skip_semamark, or both --semamark_dir and --semamark_cl_mlp_model_path, "
            "or point --semamark_input_dir at an existing SemaMark generation directory."
        )
    return run_semamark_generation(
        semamark_dir=args.semamark_dir,
        output_dir=results_dir / "semamark" / "generated",
        model_name_or_path=args.semamark_model_name_or_path,
        cl_mlp_model_path=args.semamark_cl_mlp_model_path,
        hf_cache_dir=args.semamark_hf_cache_dir,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        min_prompt_tokens=args.prompt_tokens,
        gamma=args.semamark_gamma,
        delta=args.semamark_delta,
        cl_k=args.semamark_cl_k,
        cl_discrete_value_number=args.semamark_cl_discrete_value_number,
        mean_pooling=args.semamark_mean_pooling,
        cl_pooling_method=args.semamark_cl_pooling_method,
        flag_kmeans=args.semamark_flag_kmeans,
        use_gpu=args.semamark_use_gpu,
    )


def main():
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    records, components = generate_records(args)
    ours_dir = args.results_dir / "ours"
    ours_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, ours_dir / "generated.jsonl")

    ours_summary = {}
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
        detail_path = ours_dir / f"{attack_method}_details.jsonl"
        write_jsonl(summary.pop("per_sample"), detail_path)
        summary["detail_path"] = str(detail_path)
        ours_summary[attack_method] = summary

    semamark_summary = None
    semamark_input_dir = _ensure_semamark_generations(args, args.results_dir)
    if semamark_input_dir is not None:
        semamark_dir = args.results_dir / "semamark"
        clean_eval = run_semamark_evaluation(
            semamark_dir=args.semamark_dir,
            input_dir=semamark_input_dir,
            output_dir=semamark_dir / "clean_eval",
            model_name_or_path=args.semamark_model_name_or_path,
            cl_mlp_model_path=args.semamark_cl_mlp_model_path,
            hf_cache_dir=args.semamark_hf_cache_dir,
            gamma=args.semamark_gamma,
            delta=args.semamark_delta,
            cl_k=args.semamark_cl_k,
            cl_discrete_value_number=args.semamark_cl_discrete_value_number,
            mean_pooling=args.semamark_mean_pooling,
            cl_pooling_method=args.semamark_cl_pooling_method,
            flag_kmeans=args.semamark_flag_kmeans,
            use_gpu=args.semamark_use_gpu,
        )

        semamark_summary = {}
        for attack_method in args.attack_methods:
            attacked_dir = write_semamark_attacked_dir(
                input_dir=semamark_input_dir,
                output_dir=semamark_dir / f"{attack_method}_attack",
                attack_method=attack_method,
                vocab=components["attack_vocabulary"],
                synonym_clusters=components["synonym_clusters"],
                substitution_rate=args.substitution_rate,
                deletion_rate=args.deletion_rate,
                insertion_rate=args.insertion_rate,
                edit_fraction=args.edit_fraction,
                copy_paste_segment_tokens=args.copy_paste_segment_tokens,
                copy_paste_num_insertions=args.copy_paste_num_insertions,
            )
            attacked_eval = run_semamark_evaluation(
                semamark_dir=args.semamark_dir,
                input_dir=attacked_dir,
                output_dir=semamark_dir / f"{attack_method}_eval",
                model_name_or_path=args.semamark_model_name_or_path,
                cl_mlp_model_path=args.semamark_cl_mlp_model_path,
                hf_cache_dir=args.semamark_hf_cache_dir,
                gamma=args.semamark_gamma,
                delta=args.semamark_delta,
                cl_k=args.semamark_cl_k,
                cl_discrete_value_number=args.semamark_cl_discrete_value_number,
                mean_pooling=args.semamark_mean_pooling,
                cl_pooling_method=args.semamark_cl_pooling_method,
                flag_kmeans=args.semamark_flag_kmeans,
                use_gpu=args.semamark_use_gpu,
            )
            semamark_summary[attack_method] = summarize_semamark_results(
                clean_eval,
                attacked_eval,
                target_fpr=args.target_fpr,
            )

    comparison = {
        "ours": ours_summary,
        "semamark": semamark_summary,
        "configuration": {
            "attack_methods": args.attack_methods,
            "target_fpr": args.target_fpr,
            "num_samples": args.num_samples,
            "max_new_tokens": args.max_new_tokens,
        },
    }
    output_path = args.results_dir / "comparison_summary.json"
    output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
