"""Replay of a prior mathematical example, not a fresh validation."""

from fractions import Fraction as F
from itertools import product, combinations
from base import ensure

WORDS = list(product((-1, 1), repeat=3))
H = WORDS[4:]


def loss(w, f):
    e = 0
    for v in (0, 1):
        group = [(q, x) for q, x, b in zip(w, WORDS, f) if b == v]
        p = sum(q for q, x in group)
        if p:
            e += 3 * p - sum(sum(q * x[j] for q, x in group) ** 2 for j in range(3)) / p
    return e


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def partition(f):
    return tuple(i != f[0] for i in f)


def frontier(pairs):
    best = set()
    for x, y in sorted(pairs):
        if all(b > y for a, b in best):
            best.add((x, y))
    return best


def enumerate_costs(rho):
    bits = [(False,) + f for f in product((False, True), repeat=7) if sum(f) == 4]
    codes = [c for c in combinations(bits, 3) if len(set(zip(*c))) == 8]
    ensure(len(codes) == 840, "code enumeration")
    major = [partition([dot(x, h) > 0 for x in WORDS]) for h in H]
    direct = [partition([x[j] > 0 for x in WORDS]) for j in range(3)]
    first = []
    second = []
    for h in H:
        w = [(1 - rho) / 8 + (rho / 2) * int(abs(dot(h, x)) == 3) for x in WORDS]
        first.append({f: loss(w, f) for f in bits})
        second.append(
            {
                (f, g, c): loss([q * int(v == c) for v, q in zip(f, w)], g)
                for f in bits
                for g in bits
                for c in (False, True)
                if f != g and sum(a and b for a, b in zip(f, g)) == 2
            }
        )

    def options(code, i):
        return [
            (
                first[i][f],
                sum(min(second[i][f, g, c] for g in code if g != f) for c in (0, 1)),
            )
            for f in code
        ]

    def fixed(code):
        z = {(0, 0)}
        for i in range(4):
            z = frontier((a + x, b + y) for a, b in z for x, y in options(code, i))
        return {(x / 4, y / 4) for x, y in z}

    # Symmetry: each context can independently choose a whole code.
    def f(coll):
        return frontier(pair for code in coll for pair in fixed(code))

    out = dict(
        direct=fixed(direct),
        uniform_and_best_two=f([c for c in codes if major[-1] in c]),
        all_fixed=f(codes),
        dynamic=frontier(p for c in codes for p in options(c, 0)),
    )
    return {k: [[str(x), str(y)] for x, y in sorted(v)] for k, v in out.items()}


if __name__ == "__main__":
    for q in (F(1, 2), F(0)):
        print(q, enumerate_costs(q))
