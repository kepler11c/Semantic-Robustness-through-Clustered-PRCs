import heapq
import itertools
from dataclasses import dataclass


@dataclass(order=True)
class _Node:
    weight: float
    order: int
    token: str = None
    left: object = None
    right: object = None


class HuffmanCodec:
    def __init__(self, codes):
        self.codes = dict(codes)
        self.symbols = list(self.codes.keys())
        self.reverse_codes = {bits: token for token, bits in self.codes.items()}
        self._prefixes = set()
        for bits in self.codes.values():
            for index in range(1, len(bits)):
                self._prefixes.add(bits[:index])

    @classmethod
    def from_probabilities(cls, probabilities):
        heap = []
        counter = itertools.count()
        for token, probability in probabilities.items():
            heapq.heappush(
                heap,
                _Node(weight=max(probability, 1e-12), order=next(counter), token=token),
            )

        if len(heap) == 1:
            only = heapq.heappop(heap)
            return cls({only.token: "0"})

        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            parent = _Node(
                weight=left.weight + right.weight,
                order=next(counter),
                left=left,
                right=right,
            )
            heapq.heappush(heap, parent)

        root = heap[0]
        codes = {}
        cls._assign_codes(root, "", codes)
        return cls(codes)

    @staticmethod
    def _assign_codes(node, prefix, codes):
        if node.token is not None:
            codes[node.token] = prefix or "0"
            return
        HuffmanCodec._assign_codes(node.left, prefix + "0", codes)
        HuffmanCodec._assign_codes(node.right, prefix + "1", codes)

    def encode_tokens(self, tokens):
        return "".join(self.codes[token] for token in tokens)

    def decode_bits(self, bits):
        tokens = []
        prefix = ""
        for bit in bits:
            prefix += bit
            token = self.reverse_codes.get(prefix)
            if token is not None:
                tokens.append(token)
                prefix = ""
        return tokens, prefix

    def decode_token(self, bits):
        return self.reverse_codes.get(bits)

    def is_valid_prefix(self, bits):
        return bits in self._prefixes or bits in self.reverse_codes

    def compatible_symbols(self, prefix_bits):
        return [
            symbol
            for symbol, code in self.codes.items()
            if code.startswith(prefix_bits)
        ]

    def conditional_bit_probability(self, token_distribution, prefix_bits):
        compatible_mass = 0.0
        one_mass = 0.0
        for token, probability in token_distribution.items():
            code = self.codes[token]
            if not code.startswith(prefix_bits):
                continue
            compatible_mass += probability
            next_prefix = prefix_bits + "1"
            if code.startswith(next_prefix):
                one_mass += probability
        if compatible_mass == 0.0:
            raise ValueError(f"Prefix {prefix_bits!r} is incompatible with the codebook.")
        return one_mass / compatible_mass
