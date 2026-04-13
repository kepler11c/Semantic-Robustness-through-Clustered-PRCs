import random
import re

from src.text_utils import detokenize, extract_word_tokens, tokenize


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def apply_token_edit_attack(
    text,
    vocab,
    substitution_rate=0.1,
    deletion_rate=0.05,
    insertion_rate=0.05,
    seed=0,
):
    rng = random.Random(seed)
    tokens = tokenize(text)
    attacked = []
    for token in tokens:
        if rng.random() < deletion_rate:
            continue
        if vocab and rng.random() < substitution_rate:
            token = rng.choice(vocab)
        attacked.append(token)
        if vocab and rng.random() < insertion_rate:
            attacked.append(rng.choice(vocab))
    return detokenize(attacked)


def apply_random_edit_attack(text, vocab, edit_fraction=0.15, seed=0):
    deletion_rate = edit_fraction * 0.5
    substitution_rate = edit_fraction * 0.5
    return apply_token_edit_attack(
        text,
        vocab=vocab,
        substitution_rate=substitution_rate,
        deletion_rate=deletion_rate,
        insertion_rate=0.0,
        seed=seed,
    )


def apply_scramble_attack(text, seed=0):
    rng = random.Random(seed)
    sentences = [sentence for sentence in SENTENCE_SPLIT_RE.split(text.strip()) if sentence]
    if len(sentences) <= 1:
        tokens = tokenize(text)
        rng.shuffle(tokens)
        return detokenize(tokens)
    rng.shuffle(sentences)
    return " ".join(sentences)


def apply_copy_paste_attack(text, donor_text, segment_tokens=12, num_insertions=1, seed=0):
    rng = random.Random(seed)
    target_tokens = tokenize(text)
    donor_tokens = tokenize(donor_text)
    if not target_tokens or not donor_tokens:
        return text

    attacked = target_tokens[:]
    segment_tokens = max(1, min(segment_tokens, len(donor_tokens)))
    for _ in range(max(1, num_insertions)):
        donor_start = rng.randrange(max(1, len(donor_tokens) - segment_tokens + 1))
        donor_segment = donor_tokens[donor_start : donor_start + segment_tokens]
        if len(attacked) <= segment_tokens:
            attacked = donor_segment[:]
            continue
        target_start = rng.randrange(max(1, len(attacked) - segment_tokens + 1))
        attacked[target_start : target_start + segment_tokens] = donor_segment
    return detokenize(attacked)


def apply_cluster_synonym_attack(text, synonym_clusters, substitution_rate=0.25, seed=0):
    rng = random.Random(seed)
    words = extract_word_tokens(text)
    if not words:
        return text

    member_to_cluster = {}
    max_phrase_length = 1
    min_phrase_length = None
    for cluster in synonym_clusters:
        for member in cluster.members:
            member_to_cluster[tuple(member)] = cluster
            max_phrase_length = max(max_phrase_length, len(member))
            min_phrase_length = len(member) if min_phrase_length is None else min(min_phrase_length, len(member))

    if not member_to_cluster:
        return detokenize(words)

    min_phrase_length = min_phrase_length or 1
    attacked = []
    index = 0
    while index < len(words):
        replacement = None
        match_length = 0
        for length in range(min(max_phrase_length, len(words) - index), min_phrase_length - 1, -1):
            candidate = tuple(words[index : index + length])
            cluster = member_to_cluster.get(candidate)
            if cluster is None:
                continue
            replacement = list(candidate)
            match_length = length
            if rng.random() < substitution_rate and len(cluster.members) > 1:
                alternatives = [member for member in cluster.members if member != candidate]
                if alternatives:
                    replacement = list(rng.choice(alternatives))
            break

        if replacement is None:
            attacked.append(words[index])
            index += 1
            continue

        attacked.extend(replacement)
        index += match_length

    return detokenize(attacked)


def apply_named_attack(
    attack_method,
    text,
    *,
    seed=0,
    vocab=None,
    donor_text=None,
    synonym_clusters=None,
    substitution_rate=0.25,
    deletion_rate=0.05,
    insertion_rate=0.05,
    edit_fraction=0.15,
    copy_paste_segment_tokens=12,
    copy_paste_num_insertions=1,
):
    if attack_method == "none":
        return text
    if attack_method == "token_edit":
        return apply_token_edit_attack(
            text,
            vocab=vocab or [],
            substitution_rate=substitution_rate,
            deletion_rate=deletion_rate,
            insertion_rate=insertion_rate,
            seed=seed,
        )
    if attack_method == "random_edit":
        return apply_random_edit_attack(
            text,
            vocab=vocab or [],
            edit_fraction=edit_fraction,
            seed=seed,
        )
    if attack_method == "scramble":
        return apply_scramble_attack(text, seed=seed)
    if attack_method == "copy_paste":
        return apply_copy_paste_attack(
            text,
            donor_text=donor_text or text,
            segment_tokens=copy_paste_segment_tokens,
            num_insertions=copy_paste_num_insertions,
            seed=seed,
        )
    if attack_method == "synonym":
        return apply_cluster_synonym_attack(
            text,
            synonym_clusters=synonym_clusters or [],
            substitution_rate=substitution_rate,
            seed=seed,
        )
    raise ValueError(f"Unsupported attack method: {attack_method}")


def token_edit_distance(left_text, right_text):
    left = tokenize(left_text)
    right = tokenize(right_text)
    rows = len(left) + 1
    cols = len(right) + 1
    table = [[0] * cols for _ in range(rows)]
    for row in range(rows):
        table[row][0] = row
    for col in range(cols):
        table[0][col] = col
    for row in range(1, rows):
        for col in range(1, cols):
            substitution_cost = 0 if left[row - 1] == right[col - 1] else 1
            table[row][col] = min(
                table[row - 1][col] + 1,
                table[row][col - 1] + 1,
                table[row - 1][col - 1] + substitution_cost,
            )
    return table[-1][-1]
