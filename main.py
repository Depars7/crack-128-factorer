#!/usr/bin/env python3
"""Crack 128: factor up to 128 integers below 2^62, fastest.

Pipeline per number: batch trial division by primorial gcd (one gcd strips
every small prime factor at once), deterministic Miller-Rabin for < 2^64
(built-in modular pow), then Pollard-Brent with batched gcd for the hard
composite remainder. Deterministic seeds keep both graded runs identical.
"""
import sys
from math import gcd, isqrt

# Primes up to 1000, sieved at import (fast, tiny).
def _sieve(limit=1000):
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if flags[i]:
            flags[i * i :: i] = b"\x00" * len(flags[i * i :: i])
    return [i for i, f in enumerate(flags) if f]

SMALL_PRIMES = _sieve()
# Primorial-style batches: product of consecutive small primes, each batch
# product below 2^62 so one gcd per batch tests ~15 primes at once.
_BATCHES = []
_acc = 1
_batch = []
for _p in SMALL_PRIMES:
    if _acc > (1 << 62) // _p:
        _BATCHES.append((_acc, _batch))
        _acc, _batch = 1, []
    _acc *= _p
    _batch.append(_p)
if _batch:
    _BATCHES.append((_acc, _batch))

# Deterministic Miller-Rabin bases for n < 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True

def pollard_brent(n):
    """One nontrivial factor of composite n; deterministic polynomial walk."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    seed = 1
    while True:
        y = seed + 1
        c = seed
        m = 256
        g = r = q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        seed += 1

def factor(n, out):
    # Strip small factors batch by batch.
    for product, primes in _BATCHES:
        if n == 1:
            return
        if gcd(n, product) == 1:
            continue
        for p in primes:
            while n % p == 0:
                out.append(p)
                n //= p
            if n == 1:
                return
        # A prime remainder smaller than the next batch needs no more work.
        if primes[-1] * primes[-1] > n:
            break
    if n == 1:
        return
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out.append(m)
            continue
        # Perfect square shortcut: one isqrt beats a rho walk.
        root = isqrt(m)
        if root * root == m:
            stack.append(root)
            stack.append(root)
            continue
        d = pollard_brent(m)
        stack.append(d)
        stack.append(m // d)

def solve():
    import os
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        # Local sample check: stdin in, stdout out.
        data = sys.stdin.buffer.read().split()
        if not data:
            return
        nums = [int(tok) for tok in data]
        lines = []
        for value in nums[1:1 + nums[0]]:
            factors = []
            factor(value, factors)
            factors.sort()
            lines.append(" ".join(map(str, factors)))
        sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = [int(tok) for tok in fh.read().split()]
        lines = []
        for value in nums[1:1 + nums[0]]:
            factors = []
            factor(value, factors)
            factors.sort()
            lines.append(" ".join(map(str, factors)))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass

if __name__ == "__main__":
    solve()
