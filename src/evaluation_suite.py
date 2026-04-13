import json
import math
from pathlib import Path

from src.attacks import apply_named_attack, token_edit_distance
from src.huffman import HuffmanCodec
from src.latest_prc import PRCParameters, load_key, load_or_create_key
from src.text_model import GPT2PhraseLanguageModel, NGramLanguageModel, build_synonym_clusters
from src.text_utils import extract_word_tokens, load_text, sample_prompts
from src.watermark import TextWatermarker


def load_prompts(args, corpus_text):
    prompts_path = getattr(args, "prompts_path", None)
    if prompts_path is not None:
        return [
            line.strip()
            for line in Path(prompts_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][: args.num_samples]
    return sample_prompts(
        corpus_text,
        count=args.num_samples,
        prompt_tokens=args.prompt_tokens,
        seed=args.seed,
    )


def build_model(corpus_text, args):
    if args.model_backend == "gpt2":
        return GPT2PhraseLanguageModel(model_id=args.hf_model_id)
    return NGramLanguageModel.from_text(
        corpus_text,
        order=args.order,
        vocab_size=args.vocab_size,
    )


def build_synonym_codec(corpus_text, args):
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
    return synonym_clusters, codec


def build_prc_parameters(args):
    return PRCParameters(
        construction=args.prc_construction,
        security_parameter=args.security_parameter,
        fold=args.fold,
        noise_rate=args.noise_rate,
        false_positive_bits=args.false_positive_bits,
        repetition_factor=args.repetition_factor,
        allowed_test_mismatches=args.allowed_test_mismatches,
        recovery_trials=args.recovery_trials,
        match_hamming_radius=args.match_hamming_radius,
        min_agreement_ratio=args.min_agreement_ratio,
        parity_weight=getattr(args, "parity_weight", 3),
        false_positive_rate=getattr(args, "false_positive_rate", 1e-6),
        block_length=getattr(args, "block_length", 0),
    )


def build_watermarker(args, create_key=True):
    corpus_text = load_text(args.corpus_path)
    model = build_model(corpus_text, args)
    synonym_clusters, codec = build_synonym_codec(corpus_text, args)
    prc_params = build_prc_parameters(args)
    if create_key:
        prc_key = load_or_create_key(args.key_path, prc_params, seed=args.seed)
    else:
        prc_key = load_key(args.key_path, PRCParameters)
    watermarker = TextWatermarker(
        model=model,
        codec=codec,
        prc_key=prc_key,
        synonym_clusters=synonym_clusters,
    )
    attack_vocabulary = sorted(set(extract_word_tokens(corpus_text)))
    return {
        "corpus_text": corpus_text,
        "model": model,
        "synonym_clusters": synonym_clusters,
        "codec": codec,
        "prc_key": prc_key,
        "watermarker": watermarker,
        "attack_vocabulary": attack_vocabulary,
    }


def generate_records(args):
    components = build_watermarker(args, create_key=True)
    prompts = load_prompts(args, components["corpus_text"])
    watermarker = components["watermarker"]
    records = []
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
        records.append(
            {
                "id": sample_index,
                "prompt": prompt,
                "plain_text": plain.text,
                "plain_tokens": plain.tokens,
                "plain_clusters": plain.clusters,
                "plain_phrases": plain.phrases,
                "plain_bits": plain.bits,
                "plain_prc_blocks_used": plain.prc_blocks_used,
                "watermarked_text": watermarked.text,
                "watermarked_tokens": watermarked.tokens,
                "watermarked_clusters": watermarked.clusters,
                "watermarked_phrases": watermarked.phrases,
                "watermarked_bits": watermarked.bits,
                "watermarked_prc_blocks_used": watermarked.prc_blocks_used,
                "prc_block_bits": watermarked.prc_block_bits,
            }
        )
    return records, components


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _calibrated_threshold(scores, target_fpr):
    if not scores:
        return 1
    unique_scores = sorted(set(scores))
    threshold = unique_scores[-1] + 1
    for candidate in unique_scores:
        if sum(score >= candidate for score in scores) / len(scores) <= target_fpr:
            threshold = candidate
            break
    return threshold


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def evaluate_ours_records(
    watermarker,
    records,
    *,
    attack_method,
    target_fpr,
    attack_vocabulary,
    synonym_clusters,
    substitution_rate=0.25,
    deletion_rate=0.05,
    insertion_rate=0.05,
    edit_fraction=0.15,
    copy_paste_segment_tokens=12,
    copy_paste_num_insertions=1,
    compute_perplexity=False,
):
    plain_scores = []
    clean_scores = []
    attacked_scores = []
    per_sample = []

    plain_perplexities = []
    watermarked_perplexities = []
    attacked_perplexities = []

    for idx, record in enumerate(records):
        attacked_text = apply_named_attack(
            attack_method,
            record["watermarked_text"],
            seed=idx,
            vocab=attack_vocabulary,
            donor_text=record["plain_text"],
            synonym_clusters=synonym_clusters,
            substitution_rate=substitution_rate,
            deletion_rate=deletion_rate,
            insertion_rate=insertion_rate,
            edit_fraction=edit_fraction,
            copy_paste_segment_tokens=copy_paste_segment_tokens,
            copy_paste_num_insertions=copy_paste_num_insertions,
        )
        plain_detection = watermarker.detect(record["plain_text"])
        clean_detection = watermarker.detect(record["watermarked_text"])
        attacked_detection = watermarker.detect(attacked_text)

        plain_scores.append(plain_detection["agreement"])
        clean_scores.append(clean_detection["agreement"])
        attacked_scores.append(attacked_detection["agreement"])

        if compute_perplexity and hasattr(watermarker.model, "text_perplexity"):
            plain_perplexities.append(watermarker.model.text_perplexity(record["plain_text"]))
            watermarked_perplexities.append(watermarker.model.text_perplexity(record["watermarked_text"]))
            attacked_perplexities.append(watermarker.model.text_perplexity(attacked_text))

        per_sample.append(
            {
                "id": record["id"],
                "prompt": record["prompt"],
                "plain_text": record["plain_text"],
                "watermarked_text": record["watermarked_text"],
                "attacked_text": attacked_text,
                "plain_score": plain_detection["agreement"],
                "clean_score": clean_detection["agreement"],
                "attacked_score": attacked_detection["agreement"],
                "token_edit_distance": token_edit_distance(record["watermarked_text"], attacked_text),
            }
        )

    threshold = _calibrated_threshold(plain_scores, target_fpr=target_fpr)
    clean_tpr = _mean([score >= threshold for score in clean_scores])
    attacked_tpr = _mean([score >= threshold for score in attacked_scores])
    observed_fpr = _mean([score >= threshold for score in plain_scores])
    return {
        "attack_method": attack_method,
        "samples": len(records),
        "threshold": threshold,
        "target_fpr": target_fpr,
        "observed_fpr": observed_fpr,
        "clean_tpr": clean_tpr,
        "attacked_tpr": attacked_tpr,
        "avg_plain_score": _mean(plain_scores),
        "avg_clean_score": _mean(clean_scores),
        "avg_attacked_score": _mean(attacked_scores),
        "avg_token_edit_distance": _mean([sample["token_edit_distance"] for sample in per_sample]),
        "avg_bits_per_token": _mean(
            [
                len(record["watermarked_bits"]) / max(1, len(record["watermarked_tokens"]))
                for record in records
            ]
        ),
        "avg_prc_blocks_used": _mean(
            [record["watermarked_prc_blocks_used"] for record in records]
        ),
        "avg_plain_perplexity": _mean(plain_perplexities) if plain_perplexities else None,
        "avg_watermarked_perplexity": _mean(watermarked_perplexities) if watermarked_perplexities else None,
        "avg_attacked_perplexity": _mean(attacked_perplexities) if attacked_perplexities else None,
        "per_sample": per_sample,
    }
