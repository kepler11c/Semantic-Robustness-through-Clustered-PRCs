import random
import re
from pathlib import Path


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WORD_RE = re.compile(r"^[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*$", re.UNICODE)
NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", "%", ")", "]", "}", "'"}
NO_SPACE_AFTER = {"(", "[", "{", '"'}


def tokenize(text):
    return TOKEN_RE.findall(text)


def detokenize(tokens):
    pieces = []
    for token in tokens:
        if not pieces:
            pieces.append(token)
            continue
        if token in NO_SPACE_BEFORE or pieces[-1] in NO_SPACE_AFTER:
            pieces[-1] += token
        else:
            pieces.append(" " + token)
    return "".join(pieces)


def load_text(path):
    return Path(path).read_text(encoding="utf-8")


def is_word_token(token):
    return bool(WORD_RE.match(token))


def extract_word_tokens(text):
    return [token for token in tokenize(text) if is_word_token(token)]


def sample_prompts(text, count, prompt_tokens, seed):
    rng = random.Random(seed)
    tokens = tokenize(text)
    if len(tokens) <= prompt_tokens + 1:
        return [detokenize(tokens)]
    starts = list(range(0, len(tokens) - prompt_tokens))
    rng.shuffle(starts)
    prompts = []
    for start in starts:
        prompt = detokenize(tokens[start : start + prompt_tokens])
        if prompt.strip():
            prompts.append(prompt)
        if len(prompts) >= count:
            break
    return prompts
