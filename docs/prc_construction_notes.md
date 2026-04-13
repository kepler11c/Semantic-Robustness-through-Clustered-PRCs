# PRC Construction Notes

## Current repo default

The repo now defaults to a **substitution-robust PRC backend** over semantic cluster IDs.

Why:

- The watermarking layer already maps text into synonym-cluster substitutions.
- In that representation, many practical edits look closer to substitutions than to arbitrary insertions/deletions.
- This makes the section-6 style construction a better fit for experimentation than the section-5 folded Reed-Solomon route.

## What the old backend was

The `frs_approx` backend is an approximate implementation inspired by CGG+25 Algorithm 1:

- folded RS-style symbols
- `(index, symbol)` bit packing
- per-index symbol permutations
- one-time pad masking
- sliding-window candidate recovery

It is retained only as a comparison backend.

## Why section 5 is a bad practical target here

The section-5 watermark theorem in CGG+25 routes robustness through three losses:

1. Entropy-to-substitution gap:
   the watermark output is already within roughly `1/2 - Ω(alpha^2)` substitutions of the PRC codeword.

2. Substitution-edit PRC robustness:
   theorem 5.7 only gives edit tolerance about `~O(p_sub^3)`.

3. PRC-to-watermark conversion:
   lemma 5.17 loses another factor of `sqrt(epsilon_H)`, which becomes another factor of `alpha`.

With `p_sub = alpha^2`, this yields about `~O(alpha^7)` edit robustness.

## Practical construction choice

For this repo, the more practical default is:

- semantic synonym clusters for robustness to paraphrastic substitutions
- a substitution-robust PRC backend with permutation + one-time pad + test bits
- benchmarking against substitution/edit attacks at the text level

This is not meant to settle the coding-theory question. It is meant to give a runnable baseline that matches the semantic-cluster text pipeline more honestly than the section-5 FRS path.
