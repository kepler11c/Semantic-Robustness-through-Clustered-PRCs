import argparse
import json
from pathlib import Path

from src.huffman import HuffmanCodec
from src.latest_prc import PRCParameters, load_or_create_key
from src.text_model import GPT2PhraseLanguageModel, NGramLanguageModel, build_synonym_clusters
from src.text_utils import load_text, sample_prompts
from src.watermark import TextWatermarker


def parse_args():
    parser = argparse.ArgumentParser(description="Generate plain and watermarked text samples.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--prompts_path", type=Path, default=None)
    parser.add_argument("--output_path", type=Path, default=Path("results/generated.jsonl"))
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--num_samples", type=int, default=10)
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
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--security_parameter", type=int, default=6)
    parser.add_argument("--noise_rate", type=float, default=0.0)
    parser.add_argument("--false_positive_rate", type=float, default=1e-6)
    parser.add_argument("--parity_weight", type=int, default=3)
    parser.add_argument("--block_length", type=int, default=0)
    return parser.parse_args()


def load_prompts(args, corpus_text):
    if args.prompts_path is not None:
        return [
            line.strip()
            for line in args.prompts_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][: args.num_samples]
    return sample_prompts(
        corpus_text,
        count=args.num_samples,
        prompt_tokens=args.prompt_tokens,
        seed=args.seed,
    )


def main():
    args = parse_args()
    corpus_text = load_text(args.corpus_path)
    prompts = load_prompts(args, corpus_text)
    if args.model_backend == "gpt2":
        model = GPT2PhraseLanguageModel(model_id=args.hf_model_id)
    else:
        model = NGramLanguageModel.from_text(
            corpus_text,
            order=args.order,
            vocab_size=args.vocab_size,
        )
    synonym_clusters = build_synonym_clusters(
        corpus_text,
        min_words=args.min_phrase_words,
        max_words=args.max_phrase_words,
        max_clusters=args.max_synonym_clusters,
        max_candidates=args.max_candidate_phrases,
        cluster_backend=args.cluster_backend,
        similarity_threshold=args.cluster_similarity_threshold,
        embedding_model=args.cluster_embedding_model,
    )
    codec = HuffmanCodec.from_probabilities(
        {cluster.cluster_id: cluster.prior for cluster in synonym_clusters}
    )
    prc_params = PRCParameters(
        security_parameter=args.security_parameter,
        noise_rate=args.noise_rate,
        false_positive_rate=args.false_positive_rate,
        parity_weight=args.parity_weight,
        block_length=args.block_length,
    )
    prc_key = load_or_create_key(args.key_path, prc_params, seed=args.seed)
    watermarker = TextWatermarker(
        model=model,
        codec=codec,
        prc_key=prc_key,
        synonym_clusters=synonym_clusters,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for sample_index, prompt in enumerate(prompts):
            plain = watermarker.generate(
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                watermarked=False,
                seed=args.seed + 2 * sample_index,
            )
            watermarked = watermarker.generate(
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                watermarked=True,
                seed=args.seed + 2 * sample_index + 1,
            )
            record = {
                "id": sample_index,
                "prompt": prompt,
                "plain_text": plain.text,
                "plain_tokens": plain.tokens,
                "plain_clusters": plain.clusters,
                "plain_phrases": plain.phrases,
                "plain_bits": plain.bits,
                "watermarked_text": watermarked.text,
                "watermarked_tokens": watermarked.tokens,
                "watermarked_clusters": watermarked.clusters,
                "watermarked_phrases": watermarked.phrases,
                "watermarked_bits": watermarked.bits,
                "prc_block_bits": watermarked.prc_block_bits,
            }
            handle.write(json.dumps(record) + "\n")

    print(f"Wrote {len(prompts)} samples to {args.output_path}")
    print(f"Saved PRC key to {args.key_path}")


if __name__ == "__main__":
    main()
