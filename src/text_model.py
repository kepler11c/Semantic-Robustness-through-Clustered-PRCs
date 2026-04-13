import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from src.text_utils import detokenize, extract_word_tokens


def _normalize_log_scores(log_scores):
    if not log_scores:
        return {}
    max_log_score = max(log_scores.values())
    weights = {
        symbol: math.exp(score - max_log_score)
        for symbol, score in log_scores.items()
    }
    total = sum(weights.values())
    return {symbol: weight / total for symbol, weight in weights.items()}


def _weighted_choice(probabilities, rng):
    threshold = rng.random()
    cumulative = 0.0
    items = list(probabilities.items())
    for item, probability in items:
        cumulative += probability
        if threshold <= cumulative:
            return item
    return items[-1][0]


@dataclass(frozen=True)
class SynonymCluster:
    cluster_id: str
    head_phrase: tuple
    members: tuple
    prior: float


def extract_phrase_candidates(text, min_words=3, max_words=8, max_candidates=256, min_count=1):
    words = extract_word_tokens(text)
    counts = Counter()
    for start in range(len(words)):
        for length in range(min_words, max_words + 1):
            end = start + length
            if end > len(words):
                break
            counts[tuple(words[start:end])] += 1

    phrases = [
        phrase
        for phrase, count in counts.most_common(max_candidates)
        if count >= min_count
    ]
    if not phrases:
        phrases = [phrase for phrase, _ in counts.most_common(max_candidates)]
    return counts, phrases


def build_synonym_clusters(
    text,
    min_words=3,
    max_words=8,
    max_clusters=64,
    max_candidates=256,
    min_count=1,
    cluster_backend="embedding",
    similarity_threshold=0.72,
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
):
    counts, candidates = extract_phrase_candidates(
        text,
        min_words=min_words,
        max_words=max_words,
        max_candidates=max_candidates,
        min_count=min_count,
    )
    if not candidates:
        raise ValueError("Unable to extract any candidate phrases from the corpus.")

    if cluster_backend == "surface":
        return _build_surface_clusters(candidates, counts, max_clusters=max_clusters)
    return _build_embedding_clusters(
        candidates,
        counts,
        max_clusters=max_clusters,
        similarity_threshold=similarity_threshold,
        embedding_model=embedding_model,
    )


def _build_surface_clusters(candidates, counts, max_clusters):
    selected = candidates[:max_clusters]
    total = sum(counts[phrase] for phrase in selected)
    return [
        SynonymCluster(
            cluster_id=f"cluster_{index}",
            head_phrase=phrase,
            members=(phrase,),
            prior=counts[phrase] / total if total else 1 / len(selected),
        )
        for index, phrase in enumerate(selected)
    ]


def _build_embedding_clusters(candidates, counts, max_clusters, similarity_threshold, embedding_model):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model)
    candidate_texts = [" ".join(phrase) for phrase in candidates]
    embeddings = model.encode(candidate_texts, normalize_embeddings=True)

    order = sorted(range(len(candidates)), key=lambda idx: (-counts[candidates[idx]], candidate_texts[idx]))
    raw_clusters = []
    for candidate_index in order:
        phrase = candidates[candidate_index]
        embedding = embeddings[candidate_index]
        best_cluster = None
        best_similarity = float("-inf")
        for cluster in raw_clusters:
            similarity = float(embedding @ cluster["centroid"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_cluster = cluster

        if best_cluster is None or (
            len(raw_clusters) < max_clusters and best_similarity < similarity_threshold
        ):
            raw_clusters.append(
                {
                    "head_phrase": phrase,
                    "members": [phrase],
                    "centroid": embedding,
                    "weight": counts[phrase],
                }
            )
            continue

        if best_similarity < similarity_threshold:
            # Once the cluster budget is exhausted, assign the phrase to the closest
            # existing cluster rather than dropping it from the synonym inventory.
            best_cluster = max(
                raw_clusters,
                key=lambda cluster: float(embedding @ cluster["centroid"]),
            )

        best_cluster["members"].append(phrase)
        total_weight = best_cluster["weight"] + counts[phrase]
        best_cluster["centroid"] = (
            best_cluster["centroid"] * best_cluster["weight"] + embedding * counts[phrase]
        ) / total_weight
        norm = float((best_cluster["centroid"] @ best_cluster["centroid"]) ** 0.5)
        if norm > 0:
            best_cluster["centroid"] = best_cluster["centroid"] / norm
        best_cluster["weight"] = total_weight

    if len(raw_clusters) > max_clusters:
        raw_clusters = sorted(
            raw_clusters,
            key=lambda cluster: sum(counts[member] for member in cluster["members"]),
            reverse=True,
        )[:max_clusters]

    total = sum(sum(counts[member] for member in cluster["members"]) for cluster in raw_clusters)
    synonym_clusters = []
    for index, cluster in enumerate(raw_clusters):
        members = tuple(
            sorted(
                cluster["members"],
                key=lambda phrase: (-counts[phrase], phrase),
            )
        )
        prior_mass = sum(counts[member] for member in members) / total if total else 1 / len(raw_clusters)
        synonym_clusters.append(
            SynonymCluster(
                cluster_id=f"cluster_{index}",
                head_phrase=cluster["head_phrase"],
                members=members,
                prior=prior_mass,
            )
        )
    return synonym_clusters


class NGramLanguageModel:
    def __init__(self, vocabulary, order, alpha, context_counts):
        self.vocabulary = vocabulary
        self.order = order
        self.alpha = alpha
        self.context_counts = context_counts
        self._vocabulary_set = set(vocabulary)

    @classmethod
    def from_text(cls, text, order=3, vocab_size=256, alpha=0.1):
        tokens = extract_word_tokens(text)
        counts = Counter(tokens)
        vocabulary = [token for token, _ in counts.most_common(max(1, vocab_size - 1))]
        if "<UNK>" not in vocabulary:
            vocabulary.append("<UNK>")
        vocabulary = vocabulary[:vocab_size]
        vocabulary_set = set(vocabulary)
        mapped = [token if token in vocabulary_set else "<UNK>" for token in tokens]

        context_counts = [defaultdict(Counter) for _ in range(order)]
        for index, token in enumerate(mapped):
            for history_size in range(order):
                if history_size == 0:
                    context = ()
                else:
                    context = tuple(mapped[max(0, index - history_size) : index])
                context_counts[history_size][context][token] += 1

        return cls(vocabulary=vocabulary, order=order, alpha=alpha, context_counts=context_counts)

    def normalize_tokens(self, tokens):
        return [token if token in self._vocabulary_set else "<UNK>" for token in tokens]

    def next_token_distribution(self, history_tokens):
        history = self.normalize_tokens(history_tokens)
        for history_size in range(self.order - 1, -1, -1):
            context = tuple(history[-history_size:]) if history_size > 0 else ()
            if context in self.context_counts[history_size]:
                counter = self.context_counts[history_size][context]
                return self._smooth(counter)
        return self._smooth(Counter())

    def phrase_distribution(self, history_tokens, candidate_phrases):
        history = self.normalize_tokens(history_tokens)
        log_scores = {}
        for phrase in candidate_phrases:
            context = history[:]
            log_probability = 0.0
            for token in self.normalize_tokens(list(phrase)):
                distribution = self.next_token_distribution(context)
                log_probability += math.log(max(distribution.get(token, 0.0), 1e-12))
                context.append(token)
            log_scores[phrase] = log_probability
        return _normalize_log_scores(log_scores)

    def cluster_distribution(self, history_tokens, clusters):
        members = [member for cluster in clusters for member in cluster.members]
        phrase_probabilities = self.phrase_distribution(history_tokens, members)
        cluster_probabilities = {}
        for cluster in clusters:
            cluster_probabilities[cluster.cluster_id] = sum(
                phrase_probabilities.get(member, 0.0) for member in cluster.members
            )
        total = sum(cluster_probabilities.values())
        if total == 0:
            return {cluster.cluster_id: cluster.prior for cluster in clusters}
        return {cluster_id: probability / total for cluster_id, probability in cluster_probabilities.items()}

    def sample_cluster_member(self, history_tokens, cluster, rng):
        probabilities = self.phrase_distribution(history_tokens, cluster.members)
        return _weighted_choice(probabilities, rng)

    def _smooth(self, counter):
        total = sum(counter.values()) + self.alpha * len(self.vocabulary)
        return {
            token: (counter.get(token, 0) + self.alpha) / total
            for token in self.vocabulary
        }

    def text_perplexity(self, text):
        tokens = self.normalize_tokens(extract_word_tokens(text))
        if not tokens:
            return float("inf")
        history = []
        total_log_probability = 0.0
        for token in tokens:
            distribution = self.next_token_distribution(history)
            total_log_probability += math.log(max(distribution.get(token, 0.0), 1e-12))
            history.append(token)
        return math.exp(-total_log_probability / len(tokens))


class GPT2PhraseLanguageModel:
    def __init__(self, model_id="openai-community/gpt2", device=None, max_context_tokens=256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_context_tokens = max_context_tokens

    def normalize_tokens(self, tokens):
        return [token for token in tokens if token]

    def phrase_distribution(self, history_tokens, candidate_phrases):
        history = self.normalize_tokens(history_tokens)
        context_text = detokenize(history)
        log_scores = {}
        for phrase in candidate_phrases:
            log_scores[phrase] = self._score_phrase(context_text, phrase)
        return _normalize_log_scores(log_scores)

    def cluster_distribution(self, history_tokens, clusters):
        members = [member for cluster in clusters for member in cluster.members]
        phrase_probabilities = self.phrase_distribution(history_tokens, members)
        cluster_probabilities = {}
        for cluster in clusters:
            cluster_probabilities[cluster.cluster_id] = sum(
                phrase_probabilities.get(member, 0.0) for member in cluster.members
            )
        total = sum(cluster_probabilities.values())
        if total == 0:
            return {cluster.cluster_id: cluster.prior for cluster in clusters}
        return {cluster_id: probability / total for cluster_id, probability in cluster_probabilities.items()}

    def sample_cluster_member(self, history_tokens, cluster, rng):
        probabilities = self.phrase_distribution(history_tokens, cluster.members)
        return _weighted_choice(probabilities, rng)

    def _score_phrase(self, context_text, phrase):
        phrase_text = " ".join(phrase)
        full_text = f"{context_text} {phrase_text}".strip() if context_text else phrase_text
        full_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids
        context_ids = (
            self.tokenizer(context_text, add_special_tokens=False).input_ids
            if context_text
            else []
        )

        context_length = len(context_ids)
        if len(full_ids) > self.max_context_tokens:
            trim = len(full_ids) - self.max_context_tokens
            full_ids = full_ids[trim:]
            context_length = max(0, context_length - trim)

        if context_length >= len(full_ids):
            return -1e9

        eos = self.tokenizer.eos_token_id
        input_ids = [eos] + full_ids
        tensor = self.torch.tensor([input_ids], device=self.device)
        with self.torch.no_grad():
            logits = self.model(tensor).logits[0]
        log_probs = self.torch.log_softmax(logits, dim=-1)

        score = 0.0
        for token_index in range(context_length, len(full_ids)):
            token_id = full_ids[token_index]
            score += float(log_probs[token_index, token_id].item())
        return score

    def text_perplexity(self, text):
        tokenized = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_context_tokens,
        )
        input_ids = tokenized["input_ids"].to(self.device)
        if input_ids.numel() <= 1:
            return float("inf")
        with self.torch.no_grad():
            outputs = self.model(input_ids=input_ids, labels=input_ids)
        return float(self.torch.exp(outputs.loss).item())
