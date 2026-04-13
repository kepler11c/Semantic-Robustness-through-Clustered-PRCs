import unittest
from pathlib import Path
from types import SimpleNamespace

from src.evaluation_suite import evaluate_ours_records, generate_records
from src.huffman import HuffmanCodec
from src.latest_prc import PRCParameters, LatestPRC, create_key
from src.text_model import NGramLanguageModel, build_synonym_clusters
from src.watermark import TextWatermarker


CORPUS = (
    "fast quick rapid pace move quickly at high speed "
    "move rapidly at high speed quick rapid move with speed "
    "fast quick rapid action move swiftly at high speed"
)


class TextPipelineTest(unittest.TestCase):
    def test_huffman_roundtrip(self):
        synonym_clusters = build_synonym_clusters(
            CORPUS,
            min_words=3,
            max_words=4,
            max_clusters=8,
            max_candidates=16,
            min_count=1,
            cluster_backend="surface",
        )
        codec = HuffmanCodec.from_probabilities(
            {cluster.cluster_id: cluster.prior for cluster in synonym_clusters}
        )
        cluster_ids = [cluster.cluster_id for cluster in synonym_clusters[:2]]
        bits = codec.encode_tokens(cluster_ids)
        decoded, remainder = codec.decode_bits(bits)
        self.assertEqual(decoded, cluster_ids)
        self.assertEqual(remainder, "")

    def test_prc_detects_its_own_codeword(self):
        params = PRCParameters(security_parameter=16, fold=2, recovery_trials=128, min_agreement_ratio=0.4)
        key = create_key(params, seed=3)
        prc = LatestPRC(key)
        encoded = prc.encode(seed=5)
        detection = prc.detect(encoded.bits)
        self.assertTrue(detection.detected)

    def test_text_watermarker_runs_end_to_end(self):
        model = NGramLanguageModel.from_text(CORPUS, order=2, vocab_size=32)
        synonym_clusters = build_synonym_clusters(
            CORPUS,
            min_words=3,
            max_words=4,
            max_clusters=8,
            max_candidates=16,
            min_count=1,
            cluster_backend="surface",
        )
        codec = HuffmanCodec.from_probabilities(
            {cluster.cluster_id: cluster.prior for cluster in synonym_clusters}
        )
        key = create_key(PRCParameters(security_parameter=16, fold=2, recovery_trials=128), seed=7)
        watermarker = TextWatermarker(
            model=model,
            codec=codec,
            prc_key=key,
            synonym_clusters=synonym_clusters,
        )
        result = watermarker.generate("fast quick rapid", max_new_tokens=12, watermarked=True, seed=11)
        detection = watermarker.detect(result.text)
        self.assertTrue(result.text)
        self.assertGreater(len(result.tokens), 0)
        self.assertGreater(len(result.clusters), 0)
        self.assertGreater(len(result.phrases), 0)
        self.assertIn("detected", detection)

    def test_evaluation_harness_runs(self):
        corpus_path = Path("tests/tmp_corpus.txt")
        corpus_path.write_text(CORPUS, encoding="utf-8")
        try:
            args = SimpleNamespace(
                corpus_path=corpus_path,
                prompts_path=None,
                key_path=Path("tests/tmp_key.json"),
                num_samples=2,
                max_new_tokens=16,
                prompt_tokens=3,
                model_backend="ngram",
                hf_model_id="openai-community/gpt2",
                order=2,
                vocab_size=32,
                max_synonym_clusters=8,
                max_candidate_phrases=16,
                min_phrase_words=3,
                max_phrase_words=4,
                cluster_backend="surface",
                cluster_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                cluster_similarity_threshold=0.72,
                seed=5,
                prc_construction="substitution",
                security_parameter=6,
                fold=2,
                noise_rate=0.05,
                false_positive_bits=8,
                repetition_factor=3,
                allowed_test_mismatches=1,
                recovery_trials=64,
                match_hamming_radius=0,
                min_agreement_ratio=0.4,
            )
            records, components = generate_records(args)
            summary = evaluate_ours_records(
                components["watermarker"],
                records,
                attack_method="synonym",
                target_fpr=0.5,
                attack_vocabulary=components["attack_vocabulary"],
                synonym_clusters=components["synonym_clusters"],
            )
            self.assertEqual(summary["samples"], 2)
            self.assertIn("clean_tpr", summary)
            self.assertIn("attacked_tpr", summary)
        finally:
            if corpus_path.exists():
                corpus_path.unlink()
            key_path = Path("tests/tmp_key.json")
            if key_path.exists():
                key_path.unlink()


if __name__ == "__main__":
    unittest.main()
