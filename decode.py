import argparse
import json
from pathlib import Path

from src.huffman import HuffmanCodec
from src.latest_prc import PRCParameters, load_key
from src.text_model import GPT2PhraseLanguageModel, NGramLanguageModel, build_synonym_clusters
from src.text_utils import load_text
from src.watermark import TextWatermarker


def parse_args():
    parser = argparse.ArgumentParser(description="Detect the text watermark in one string or a JSONL file.")
    parser.add_argument("--corpus_path", type=Path, default=Path("data/sample_corpus.txt"))
    parser.add_argument("--key_path", type=Path, default=Path("keys/text_prc_key.json"))
    parser.add_argument("--input_path", type=Path, default=None)
    parser.add_argument("--output_path", type=Path, default=Path("results/detection.jsonl"))
    parser.add_argument("--field", type=str, default="watermarked_text")
    parser.add_argument("--text", type=str, default=None)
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
    return parser.parse_args()


def build_watermarker(args):
    corpus_text = load_text(args.corpus_path)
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
    prc_key = load_key(args.key_path, PRCParameters)
    return TextWatermarker(
        model=model,
        codec=codec,
        prc_key=prc_key,
        synonym_clusters=synonym_clusters,
    )


def detect_one(watermarker, text):
    result = watermarker.detect(text)
    print(json.dumps(result, indent=2))


def detect_file(args, watermarker):
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    detections = []
    with args.input_path.open("r", encoding="utf-8") as source, args.output_path.open(
        "w",
        encoding="utf-8",
    ) as sink:
        for line in source:
            record = json.loads(line)
            text = record[args.field]
            detection = watermarker.detect(text)
            enriched = {
                **record,
                "watermark_detected": detection["detected"],
                "agreement": detection["agreement"],
                "threshold": detection["threshold"],
                "non_empty_lists": detection["non_empty_lists"],
            }
            detections.append(enriched["watermark_detected"])
            sink.write(json.dumps(enriched) + "\n")
    rate = sum(detections) / max(1, len(detections))
    print(f"Wrote detections to {args.output_path}")
    print(f"Detection rate: {rate:.3f}")


def main():
    args = parse_args()
    watermarker = build_watermarker(args)
    if args.text is not None:
        detect_one(watermarker, args.text)
        return
    if args.input_path is None:
        raise SystemExit("Provide either --text or --input_path.")
    detect_file(args, watermarker)


if __name__ == "__main__":
    main()
