import random
from dataclasses import dataclass

from src.latest_prc import LatestPRC
from src.text_utils import detokenize, extract_word_tokens


def _biased_bit_probability(probability_one, target_bit):
    """
    Christ-Gunn binary watermark sampler.

    If the unbiased next-bit probability is p := Pr[b = 1] and the target PRC bit is x,
    sample the emitted bit from

        Ber(p - (-1)^x * min{p, 1 - p}).
    """
    if str(target_bit) == "1":
        return min(1.0, 2.0 * probability_one)
    return max(0.0, 2.0 * probability_one - 1.0)


@dataclass
class GenerationResult:
    text: str
    tokens: list
    clusters: list
    phrases: list
    bits: str
    prc_block_bits: int
    prc_blocks_used: int


class TextWatermarker:
    def __init__(self, model, codec, prc_key, synonym_clusters):
        self.model = model
        self.codec = codec
        self.prc = LatestPRC(prc_key)
        self.prc_key = prc_key
        self.synonym_clusters = list(synonym_clusters)
        self.cluster_by_id = {cluster.cluster_id: cluster for cluster in self.synonym_clusters}
        self.member_to_cluster = {}
        for cluster in self.synonym_clusters:
            for member in cluster.members:
                self.member_to_cluster[member] = cluster.cluster_id
        self._phrase_set = set(self.member_to_cluster)
        self._min_phrase_length = min(len(member) for member in self._phrase_set)
        self._max_phrase_length = max(len(member) for member in self._phrase_set)

    def generate(self, prompt, max_new_tokens, watermarked, seed):
        rng = random.Random(seed)
        history = self.model.normalize_tokens(extract_word_tokens(prompt))
        emitted_tokens = []
        emitted_clusters = []
        emitted_phrases = []
        emitted_bits = []
        current_block_bits = self.prc.encode(seed=rng.randrange(1 << 30)).bits if watermarked else ""
        block_offset = 0
        blocks_used = int(bool(current_block_bits))

        while len(emitted_tokens) < max_new_tokens:
            cluster_distribution = self.model.cluster_distribution(
                history + emitted_tokens,
                self.synonym_clusters,
            )
            pending_prefix = ""

            while True:
                probability_one = self.codec.conditional_bit_probability(cluster_distribution, pending_prefix)
                if watermarked:
                    if block_offset >= len(current_block_bits):
                        current_block_bits = self.prc.encode(seed=rng.randrange(1 << 30)).bits
                        block_offset = 0
                        blocks_used += 1
                    target_bit = current_block_bits[block_offset]
                    block_offset += 1
                    probability_one = _biased_bit_probability(probability_one, target_bit)

                bit = "1" if rng.random() < probability_one else "0"
                pending_prefix += bit
                emitted_bits.append(bit)
                cluster_id = self.codec.decode_token(pending_prefix)
                if cluster_id is None:
                    continue
                cluster = self.cluster_by_id[cluster_id]
                phrase = self.model.sample_cluster_member(history + emitted_tokens, cluster, rng)
                emitted_clusters.append(cluster_id)
                emitted_phrases.append(list(phrase))
                emitted_tokens.extend(list(phrase))
                break

        text = detokenize(emitted_tokens)
        return GenerationResult(
            text=text,
            tokens=emitted_tokens,
            clusters=emitted_clusters,
            phrases=emitted_phrases,
            bits="".join(emitted_bits),
            prc_block_bits=self.prc_key.params["output_bits"],
            prc_blocks_used=blocks_used,
        )

    def _segment_clusters(self, tokens):
        n = len(tokens)
        best = [(-1, []) for _ in range(n + 1)]
        best[n] = (0, [])

        for index in range(n - 1, -1, -1):
            skip_score, skip_path = best[index + 1]
            current_best = (skip_score, skip_path)
            for length in range(self._min_phrase_length, self._max_phrase_length + 1):
                candidate = tuple(tokens[index : index + length])
                if len(candidate) != length or candidate not in self._phrase_set:
                    continue
                tail_score, tail_path = best[index + length]
                if tail_score < 0:
                    continue
                score = length + tail_score
                path = [(self.member_to_cluster[candidate], candidate)] + tail_path
                if score > current_best[0]:
                    current_best = (score, path)
            best[index] = current_best

        cluster_ids = [cluster_id for cluster_id, _ in best[0][1]]
        phrases = [phrase for _, phrase in best[0][1]]
        return cluster_ids, phrases

    def detect(self, text, threshold=None):
        normalized_tokens = self.model.normalize_tokens(extract_word_tokens(text))
        cluster_ids, phrases = self._segment_clusters(normalized_tokens)
        bitstring = "".join(self.codec.codes[cluster_id] for cluster_id in cluster_ids)
        block_bits = self.prc_key.params["output_bits"]
        stride = max(1, block_bits // 8)
        best_result = None

        if len(bitstring) < block_bits:
            best_result = self.prc.detect(bitstring)
        else:
            for start in range(0, len(bitstring) - block_bits + 1, stride):
                candidate = self.prc.detect(bitstring[start : start + block_bits])
                if best_result is None or candidate.agreement > best_result.agreement:
                    best_result = candidate

        result = best_result
        detected = result.detected if threshold is None else result.agreement >= threshold
        return {
            "detected": detected,
            "agreement": result.agreement,
            "threshold": result.threshold,
            "non_empty_lists": result.non_empty_lists,
            "bits": len(bitstring),
            "tokens": len(normalized_tokens),
            "clusters": len(cluster_ids),
            "phrases": len(phrases),
        }
