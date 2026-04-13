import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _next_prime(n):
    candidate = max(2, n)
    while True:
        if all(candidate % divisor for divisor in range(2, int(candidate**0.5) + 1)):
            return candidate
        candidate += 1


def _bits_for_cardinality(size):
    return max(1, math.ceil(math.log2(max(2, size))))


def _int_to_bits(value, width):
    return format(value, f"0{width}b")


def _bits_to_list(bitstring):
    return [1 if bit == "1" else 0 for bit in bitstring]


def _list_to_bits(bits):
    return "".join("1" if bit else "0" for bit in bits)


def _invert_permutation(permutation):
    inverse = [0] * len(permutation)
    for position, value in enumerate(permutation):
        inverse[value] = position
    return inverse


def _symbol_to_int(values, field_size):
    value = 0
    for power, digit in enumerate(values):
        value += digit * (field_size**power)
    return value


def _int_to_symbol(value, field_size, fold):
    digits = []
    current = value
    for _ in range(fold):
        digits.append(current % field_size)
        current //= field_size
    return digits


def _hamming_distance(left, right):
    return sum(a != b for a, b in zip(left, right))


def _bit_neighborhood(bits, radius):
    yield bits
    if radius <= 0:
        return
    positions = range(len(bits))
    for distance in range(1, radius + 1):
        for subset in __import__("itertools").combinations(positions, distance):
            flipped = list(bits)
            for position in subset:
                flipped[position] = "1" if flipped[position] == "0" else "0"
            yield "".join(flipped)


def _evaluate_polynomial(coefficients, x, field_size):
    total = 0
    power = 1
    for coefficient in coefficients:
        total = (total + coefficient * power) % field_size
        power = (power * x) % field_size
    return total


def _solve_linear_system_mod(matrix, vector, modulus):
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]

    for column in range(size):
        pivot_row = None
        for row in range(column, size):
            if augmented[row][column] % modulus != 0:
                pivot_row = row
                break
        if pivot_row is None:
            return None
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        inverse = pow(augmented[column][column], -1, modulus)
        for idx in range(column, size + 1):
            augmented[column][idx] = (augmented[column][idx] * inverse) % modulus
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0:
                continue
            for idx in range(column, size + 1):
                augmented[row][idx] = (augmented[row][idx] - factor * augmented[column][idx]) % modulus

    return [augmented[row][size] % modulus for row in range(size)]


@dataclass
class PRCParameters:
    construction: str = "prc"
    security_parameter: int = 6
    noise_rate: float = 0.0
    false_positive_bits: int = 10
    repetition_factor: int = 5
    allowed_test_mismatches: int = 1
    fold: int = 2
    sample_count: int = 0
    max_list_size: int = 8
    recovery_trials: int = 256
    match_hamming_radius: int = 2
    min_agreement_ratio: float = 0.5
    parity_weight: int = 3
    false_positive_rate: float = 1e-6
    block_length: int = 0

    def normalized(self):
        if self.construction == "substitution":
            repetition_factor = self.repetition_factor if self.repetition_factor % 2 == 1 else self.repetition_factor + 1
            code_dimension = max(self.false_positive_bits, self.security_parameter)
            block_length = code_dimension * repetition_factor
            required_test_matches = max(1, self.false_positive_bits - self.allowed_test_mismatches)
            return {
                "construction": self.construction,
                "block_length": block_length,
                "output_bits": block_length,
                "code_dimension": code_dimension,
                "repetition_factor": repetition_factor,
                "false_positive_bits": self.false_positive_bits,
                "required_test_matches": required_test_matches,
                "noise_rate": self.noise_rate if self.noise_rate > 0 else 0.05,
            }

        if self.construction == "prc":
            n = self.block_length or max(128, self.security_parameter * 10)
            t = self.parity_weight
            num_test_bits = max(1, math.ceil(math.log2(max(2, 1.0 / self.false_positive_rate))))
            secpar = 1
            g = 1
            k = num_test_bits + 1
            r = 1
            for _ in range(8):
                secpar = max(1, int(math.log2(max(2, math.comb(n, t)))))
                g = secpar
                k = num_test_bits + g
                r = n - k - secpar
                if r >= 16:
                    break
                n = k + secpar + 32
            noise_rate = self.noise_rate
            if noise_rate <= 0 or noise_rate >= 0.5:
                noise_rate = max(0.001, 1.0 - 2.0 ** (-secpar / max(1, g * g)))
            max_bp_iter = max(1, int(math.log(max(2, n)) / math.log(max(2, t))))
            return {
                "construction": "prc",
                "block_length": n,
                "output_bits": n,
                "code_dimension": k,
                "num_parity_checks": r,
                "parity_weight": t,
                "security_parameter_derived": secpar,
                "pseudorandomness_dimension": g,
                "num_test_bits": num_test_bits,
                "noise_rate": noise_rate,
                "false_positive_rate": self.false_positive_rate,
                "false_positive_bits": self.false_positive_bits,
                "max_bp_iter": max_bp_iter,
            }

        unfolded_length = max(self.fold * 4, self.security_parameter)
        unfolded_length -= unfolded_length % self.fold
        folded_length = unfolded_length // self.fold
        field_size = _next_prime(unfolded_length + 3)
        message_length = max(2, round(unfolded_length ** (1 / (self.fold + 1))))
        sample_count = self.sample_count or max(4 * folded_length, 16)
        alphabet_size = field_size**self.fold
        index_bits = _bits_for_cardinality(folded_length)
        symbol_bits = _bits_for_cardinality(alphabet_size)
        return {
            "construction": self.construction,
            "unfolded_length": unfolded_length,
            "folded_length": folded_length,
            "field_size": field_size,
            "message_length": message_length,
            "sample_count": sample_count,
            "alphabet_size": alphabet_size,
            "index_bits": index_bits,
            "symbol_bits": symbol_bits,
            "chunk_bits": index_bits + symbol_bits,
            "output_bits": sample_count * (index_bits + symbol_bits),
            "min_agreement": max(message_length + 1, math.ceil(folded_length * self.min_agreement_ratio)),
        }


@dataclass
class PRCKey:
    params: dict
    sigma: list
    one_time_pad: list
    test_bits: list = field(default_factory=list)
    symbol_permutations: list = field(default_factory=list)
    inverse_symbol_permutations: list = field(default_factory=list)
    generator_rows: list = field(default_factory=list)
    parity_check_indices: list = field(default_factory=list)


@dataclass
class PRCEncodeResult:
    bits: str
    payload: list
    codeword: list


@dataclass
class PRCDetectionResult:
    detected: bool
    agreement: int
    threshold: int
    non_empty_lists: int


class LatestPRC:
    def __init__(self, key):
        self.key = key
        self.params = key.params
        self.inverse_sigma = _invert_permutation(key.sigma)
        if self.params["construction"] == "frs_approx":
            self._index_patterns = [
                _int_to_bits(index, self.params["index_bits"])
                for index in range(self.params["folded_length"])
            ]

    def encode(self, seed):
        if self.params["construction"] == "substitution":
            return self._encode_substitution(seed)
        if self.params["construction"] == "prc":
            return self._encode_prc(seed)
        return self._encode_frs_approx(seed)

    def detect(self, bitstring, seed=0):
        if self.params["construction"] == "substitution":
            return self._detect_substitution(bitstring)
        if self.params["construction"] == "prc":
            return self._detect_prc(bitstring)
        return self._detect_frs_approx(bitstring, seed=seed)

    def _encode_substitution(self, seed):
        rng = random.Random(seed)
        code_dimension = self.params["code_dimension"]
        repetition_factor = self.params["repetition_factor"]
        payload = list(self.key.test_bits)
        payload.extend(rng.randrange(2) for _ in range(code_dimension - len(self.key.test_bits)))
        codeword = []
        for bit in payload:
            codeword.extend([bit] * repetition_factor)

        noisy = [
            bit ^ int(rng.random() < self.params["noise_rate"])
            for bit in codeword
        ]
        permuted = [noisy[index] for index in self.key.sigma]
        masked = [bit ^ otp for bit, otp in zip(permuted, self.key.one_time_pad)]
        return PRCEncodeResult(bits=_list_to_bits(masked), payload=payload, codeword=codeword)

    def _detect_substitution(self, bitstring):
        n = self.params["block_length"]
        if len(bitstring) < n:
            return PRCDetectionResult(
                detected=False,
                agreement=0,
                threshold=self.params["required_test_matches"],
                non_empty_lists=0,
            )

        masked = _bits_to_list(bitstring[:n])
        permuted = [bit ^ otp for bit, otp in zip(masked, self.key.one_time_pad)]
        codeword = [0] * n
        for position, original_index in enumerate(self.key.sigma):
            codeword[original_index] = permuted[position]

        repetition_factor = self.params["repetition_factor"]
        decoded = []
        agreements = []
        for start in range(0, n, repetition_factor):
            block = codeword[start : start + repetition_factor]
            ones = sum(block)
            decoded_bit = 1 if ones > repetition_factor // 2 else 0
            decoded.append(decoded_bit)
            agreements.append(max(ones, repetition_factor - ones))

        agreement = sum(
            int(bit == expected)
            for bit, expected in zip(decoded[: len(self.key.test_bits)], self.key.test_bits)
        )
        threshold = self.params["required_test_matches"]
        return PRCDetectionResult(
            detected=agreement >= threshold,
            agreement=agreement,
            threshold=threshold,
            non_empty_lists=sum(agreements),
        )

    # ---- Theoretically sound PRC (LDPC-based, CGG+25 style) ----

    def _encode_prc(self, seed):
        rng = random.Random(seed)
        params = self.params
        k = params["code_dimension"]
        n = params["block_length"]
        num_test_bits = params["num_test_bits"]
        noise_rate = params["noise_rate"]

        # Build payload: test_bits || random padding (includes g pseudorandom dims)
        payload = list(self.key.test_bits[:num_test_bits])
        payload.extend(rng.randrange(2) for _ in range(k - num_test_bits))

        # Encode: codeword = G @ payload (over GF(2)), using bit-packed rows
        payload_int = 0
        for i, b in enumerate(payload):
            if b:
                payload_int |= 1 << i

        codeword = []
        for row_int in self.key.generator_rows:
            codeword.append(bin(row_int & payload_int).count("1") % 2)

        # Add BSC noise
        noisy = [bit ^ int(rng.random() < noise_rate) for bit in codeword]

        # XOR with OTP (permutation is baked into G and OTP at keygen)
        masked = [bit ^ otp for bit, otp in zip(noisy, self.key.one_time_pad)]

        return PRCEncodeResult(
            bits=_list_to_bits(masked), payload=payload, codeword=codeword
        )

    def _detect_prc(self, bitstring):
        params = self.params
        n = params["block_length"]
        if len(bitstring) < n:
            return PRCDetectionResult(
                detected=False, agreement=float("-inf"), threshold=0.0, non_empty_lists=0
            )

        received = _bits_to_list(bitstring[:n])
        noise_rate = params["noise_rate"]
        fpr = params["false_positive_rate"]
        parity_checks = self.key.parity_check_indices
        r = len(parity_checks)
        if r == 0:
            return PRCDetectionResult(
                detected=False, agreement=float("-inf"), threshold=0.0, non_empty_lists=0
            )

        # Posteriors: (1-2·ε) · (1-2·OTP_i) · (1-2·received_i)
        scale = 1.0 - 2.0 * noise_rate
        posteriors = [
            scale * (1.0 - 2.0 * otp) * (1.0 - 2.0 * bit)
            for bit, otp in zip(received, self.key.one_time_pad)
        ]

        # Parity-check Neyman-Pearson statistic (CLT-based threshold)
        _EPS = 1e-15
        score = 0.0
        variance_term = 0.0
        mean_null = 0.0

        for check in parity_checks:
            pi = 1.0
            for idx in check:
                pi *= posteriors[idx]
            pi = max(-1.0 + _EPS, min(1.0 - _EPS, pi))

            lp = math.log((1.0 + pi) / 2.0)
            lm = math.log((1.0 - pi) / 2.0)
            lprod = lp + lm

            score += lp
            mean_null += 0.5 * lprod
            variance_term += lp * lp + lm * lm - 0.5 * lprod * lprod

        const = max(_EPS, 0.5 * variance_term)
        threshold = math.sqrt(2.0 * const * math.log(max(2.0, 1.0 / fpr))) + mean_null
        detected = score >= threshold

        return PRCDetectionResult(
            detected=detected,
            agreement=score,
            threshold=threshold,
            non_empty_lists=r,
        )

    def _encode_frs_approx(self, seed):
        rng = random.Random(seed)
        coefficients = [rng.randrange(self.params["field_size"]) for _ in range(self.params["message_length"])]
        codeword = self._encode_polynomial(coefficients)
        noisy = []
        for symbol in codeword:
            if rng.random() < self.params["noise_rate"]:
                replacement = rng.randrange(self.params["alphabet_size"] - 1)
                if replacement >= symbol:
                    replacement += 1
                noisy.append(replacement)
            else:
                noisy.append(symbol)

        masked = [
            (symbol + self.key.one_time_pad[position]) % self.params["alphabet_size"]
            for position, symbol in enumerate(noisy)
        ]

        chunks = []
        for _ in range(self.params["sample_count"]):
            index = rng.randrange(self.params["folded_length"])
            permuted_position = self.key.sigma[index]
            emitted_symbol = self.key.symbol_permutations[index][masked[permuted_position]]
            chunks.append(self._chunk_to_bits(index, emitted_symbol))

        return PRCEncodeResult(bits="".join(chunks), payload=coefficients, codeword=codeword)

    def _detect_frs_approx(self, bitstring, seed=0):
        candidate_lists = self._build_candidate_lists(bitstring)
        agreement = self._recover_agreement(candidate_lists, seed=seed)
        threshold = self.params["min_agreement"] + 1
        non_empty_lists = sum(bool(values) for values in candidate_lists)
        return PRCDetectionResult(
            detected=agreement >= threshold,
            agreement=agreement,
            threshold=threshold,
            non_empty_lists=non_empty_lists,
        )

    def _encode_polynomial(self, coefficients):
        unfolded = [
            _evaluate_polynomial(coefficients, x, self.params["field_size"])
            for x in range(1, self.params["unfolded_length"] + 1)
        ]
        folded = []
        for start in range(0, len(unfolded), self.params["fold"]):
            folded.append(_symbol_to_int(unfolded[start : start + self.params["fold"]], self.params["field_size"]))
        return folded

    def _chunk_to_bits(self, index, symbol):
        return self._index_patterns[index] + _int_to_bits(symbol, self.params["symbol_bits"])

    def _build_candidate_lists(self, bitstring):
        lists = [set() for _ in range(self.params["folded_length"])]
        chunk_bits = self.params["chunk_bits"]
        if len(bitstring) < chunk_bits:
            return lists

        for start in range(len(bitstring) - chunk_bits + 1):
            window = bitstring[start : start + chunk_bits]
            index_window = window[: self.params["index_bits"]]
            symbol_window = window[self.params["index_bits"] :]
            for index, pattern in enumerate(self._index_patterns):
                if _hamming_distance(index_window, pattern) > min(1, self.params["match_hamming_radius"]):
                    continue
                for symbol_bits in _bit_neighborhood(symbol_window, self.params["match_hamming_radius"]):
                    symbol = int(symbol_bits, 2)
                    if symbol >= self.params["alphabet_size"]:
                        continue
                    raw_symbol = self.key.inverse_symbol_permutations[index][symbol]
                    destination = self.key.sigma[index]
                    lists[destination].add((raw_symbol - self.key.one_time_pad[destination]) % self.params["alphabet_size"])

        capped = []
        for values in lists:
            capped.append(sorted(values)[: self.params["max_list_size"]])
        return capped

    def _recover_agreement(self, candidate_lists, seed):
        rng = random.Random(seed)
        populated = [index for index, values in enumerate(candidate_lists) if values]
        if len(populated) < math.ceil(self.params["message_length"] / self.params["fold"]):
            return 0

        best_agreement = 0
        sample_positions = max(1, math.ceil(self.params["message_length"] / self.params["fold"]))
        for _ in range(self.params["recovery_trials"]):
            positions = rng.sample(populated, min(sample_positions, len(populated)))
            xs = []
            ys = []
            for position in positions:
                symbol = rng.choice(candidate_lists[position])
                digits = _int_to_symbol(symbol, self.params["field_size"], self.params["fold"])
                for offset, digit in enumerate(digits):
                    x = position * self.params["fold"] + offset + 1
                    xs.append(x)
                    ys.append(digit)
            xs = xs[: self.params["message_length"]]
            ys = ys[: self.params["message_length"]]
            if len(xs) < self.params["message_length"] or len(set(xs)) < self.params["message_length"]:
                continue

            vandermonde = [
                [pow(x, power, self.params["field_size"]) for power in range(self.params["message_length"])]
                for x in xs
            ]
            coefficients = _solve_linear_system_mod(vandermonde, ys, self.params["field_size"])
            if coefficients is None:
                continue

            candidate_codeword = self._encode_polynomial(coefficients)
            agreement = sum(
                1
                for position, symbol in enumerate(candidate_codeword)
                if symbol in candidate_lists[position]
            )
            best_agreement = max(best_agreement, agreement)
            if best_agreement >= self.params["min_agreement"]:
                return best_agreement
        return best_agreement


def create_key(parameters, seed):
    params = parameters.normalized()
    rng = random.Random(seed)

    if params["construction"] == "substitution":
        sigma = list(range(params["block_length"]))
        rng.shuffle(sigma)
        one_time_pad = [rng.randrange(2) for _ in range(params["block_length"])]
        test_bits = [rng.randrange(2) for _ in range(params["false_positive_bits"])]
        return PRCKey(
            params={**asdict(parameters), **params},
            sigma=sigma,
            one_time_pad=one_time_pad,
            test_bits=test_bits,
        )

    if params["construction"] == "prc":
        n = params["block_length"]
        k = params["code_dimension"]
        r = params["num_parity_checks"]
        t = params["parity_weight"]
        num_test_bits = params["num_test_bits"]

        # Random n×k generator matrix (first n-r rows are random k-bit vectors)
        generator_rows = [rng.getrandbits(k) if k > 0 else 0 for _ in range(n - r)]

        # Sparse LDPC parity checks: each check has weight t
        parity_check_indices = []
        for j in range(r):
            available = n - r + j
            count = min(t - 1, available)
            chosen = rng.sample(range(available), count) if count > 0 else []
            check_indices = chosen + [n - r + j]
            parity_check_indices.append(check_indices)
            # Generator row for this parity position = XOR of chosen rows
            new_row = 0
            for idx in chosen:
                new_row ^= generator_rows[idx]
            generator_rows.append(new_row)

        # OTP and test bits
        one_time_pad = [rng.randrange(2) for _ in range(n)]
        test_bits = [rng.randrange(2) for _ in range(num_test_bits)]

        # Random permutation to hide LDPC structure
        sigma = list(range(n))
        rng.shuffle(sigma)
        inv_sigma = _invert_permutation(sigma)

        permuted_generator_rows = [generator_rows[sigma[i]] for i in range(n)]
        permuted_otp = [one_time_pad[sigma[i]] for i in range(n)]
        permuted_checks = [
            [inv_sigma[j] for j in check] for check in parity_check_indices
        ]

        return PRCKey(
            params={**asdict(parameters), **params},
            sigma=sigma,
            one_time_pad=permuted_otp,
            test_bits=test_bits,
            generator_rows=permuted_generator_rows,
            parity_check_indices=permuted_checks,
        )

    sigma = list(range(params["folded_length"]))
    rng.shuffle(sigma)
    symbol_permutations = []
    inverse_symbol_permutations = []
    for _ in range(params["folded_length"]):
        permutation = list(range(params["alphabet_size"]))
        rng.shuffle(permutation)
        inverse = [0] * len(permutation)
        for destination, source in enumerate(permutation):
            inverse[source] = destination
        symbol_permutations.append(permutation)
        inverse_symbol_permutations.append(inverse)

    one_time_pad = [rng.randrange(params["alphabet_size"]) for _ in range(params["folded_length"])]
    return PRCKey(
        params={**asdict(parameters), **params},
        sigma=sigma,
        one_time_pad=one_time_pad,
        symbol_permutations=symbol_permutations,
        inverse_symbol_permutations=inverse_symbol_permutations,
    )


def save_key(key, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "params": key.params,
                "sigma": key.sigma,
                "one_time_pad": key.one_time_pad,
                "test_bits": key.test_bits,
                "symbol_permutations": key.symbol_permutations,
                "inverse_symbol_permutations": key.inverse_symbol_permutations,
                "generator_rows": key.generator_rows,
                "parity_check_indices": key.parity_check_indices,
            }
        ),
        encoding="utf-8",
    )


def load_key(path, parameters_cls):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    parameters = parameters_cls(
        construction=payload["params"].get("construction", "substitution"),
        security_parameter=payload["params"]["security_parameter"],
        noise_rate=payload["params"]["noise_rate"],
        false_positive_bits=payload["params"].get("false_positive_bits", 16),
        repetition_factor=payload["params"].get("repetition_factor", 7),
        allowed_test_mismatches=payload["params"].get("allowed_test_mismatches", 0),
        fold=payload["params"].get("fold", 2),
        sample_count=payload["params"].get("sample_count", 0),
        max_list_size=payload["params"].get("max_list_size", 8),
        recovery_trials=payload["params"].get("recovery_trials", 256),
        match_hamming_radius=payload["params"].get("match_hamming_radius", 2),
        min_agreement_ratio=payload["params"].get("min_agreement_ratio", 0.5),
        parity_weight=payload["params"].get("parity_weight", 3),
        false_positive_rate=payload["params"].get("false_positive_rate", 1e-6),
        block_length=payload["params"].get("block_length", 0),
    )
    normalized = parameters.normalized()
    return PRCKey(
        params={**payload["params"], **normalized},
        sigma=payload["sigma"],
        one_time_pad=payload["one_time_pad"],
        test_bits=payload.get("test_bits", []),
        symbol_permutations=payload.get("symbol_permutations", []),
        inverse_symbol_permutations=payload.get("inverse_symbol_permutations", []),
        generator_rows=payload.get("generator_rows", []),
        parity_check_indices=payload.get("parity_check_indices", []),
    )


def load_or_create_key(path, parameters, seed):
    path = Path(path)
    if path.exists():
        existing = load_key(path, PRCParameters)
        expected = {**asdict(parameters), **parameters.normalized()}
        if all(existing.params.get(field) == expected.get(field) for field in expected):
            return existing
    key = create_key(parameters, seed=seed)
    save_key(key, path)
    return key
