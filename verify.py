"""Finite Walsh and combinatorial checks for DNF concentration.

A term is a pair (support mask, required bits). Walsh transforms use integer
numerators. All probability and radical comparisons use exact arithmetic.
Run directly with Python 3.9 or later. No input data or dependencies.
"""

import ast
import operator
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import comb, gcd
from math import prod as product_of
from pathlib import Path
from random import Random


def check(ok, message):
    if not ok:
        raise ValueError(message)


def require(ok, message):
    if not ok:
        raise TypeError(message)


def audit():
    nodes = list(ast.walk(ast.parse(Path(__file__).read_text(encoding="utf-8"))))

    def dynamic_call(node):
        if not isinstance(node, ast.Call):
            return False
        target = node.func
        return getattr(target, "id", getattr(target, "attr", None)) in {"eval", "exec", "compile"}

    counts = (
        sum(isinstance(n, ast.Assert) for n in nodes),
        sum(dynamic_call(n) for n in nodes),
        sum(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in nodes),
        sum(type(n).__name__ in {"Try", "TryStar"} for n in nodes),
    )
    check(counts == (0, 0, 0, 0), "AST audit")
    return "/".join(map(str, counts))


@lru_cache(maxsize=8192)
def bits(x):
    return bin(x).count("1")


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def union_masks(masks):
    u = 0
    for m in masks:
        u |= m
    return u


@lru_cache(maxsize=2048)
def subsets(mask):
    """Submasks in increasing order for compressed Walsh transforms."""
    ans = [0]
    while ans[-1] != mask:
        ans.append((ans[-1] - mask) & mask)
    return tuple(ans)


def fixed_size(mask, count):
    for choice in combinations(indices(mask), count):
        yield sum(1 << i for i in choice)


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def walsh(a):
    a = list(a)
    size = len(a)
    check(size > 0 and (size & (size - 1)) == 0, "not a cube")
    # Each butterfly moves the low bit to the high position. After
    # log2(size) steps all axes are back in their original order.
    for _ in range(size.bit_length() - 1):
        even, odd = a[::2], a[1::2]
        a = list(map(operator.add, even, odd)) + list(map(operator.sub, even, odd))
    return a


def truth(n, terms):
    check(all(0 <= v <= m < 1 << n and v & m == v for m, v in terms), "bad mask")
    result = [0] * (1 << n)
    for mask, value in terms:
        for free in subsets(((1 << n) - 1) ^ mask):
            result[free | value] = 1
    return result


def point_terms(n, f):
    return [((1 << n) - 1, x) for x in range(1 << n) if f(x)]


def disjoint(widths):
    base, terms = 0, []
    for w in widths:
        m = ((1 << w) - 1) << base
        terms.append((m, m))
        base += w
    return terms


def transversal(w, b):
    return [
        (m, m)
        for m in (
            sum(1 << (j * b + i) for j, i in enumerate(s)) for s in product(range(b), repeat=w)
        )
    ]


@lru_cache(maxsize=1)
def examples():
    return tuple(make_examples())


def make_examples():
    yield "tribes", 9, disjoint([3] * 3)
    yield "read-once", 9, disjoint([2, 3, 4])
    yield "address", 6, [(3 | (4 << j), j | (4 << j)) for j in range(4)]
    yield "parity", 6, point_terms(6, lambda x: bits(x) % 2)
    yield "almost-parity", 6, point_terms(6, lambda x: bits(x) % 2 and x != 1)
    yield "bent", 6, point_terms(6, lambda x: bits((x >> 3) & x) % 2)
    yield "petals", 9, [(m * 2 + 1, v * 2 + 1) for m, v in disjoint([2] * 4)]
    yield "transversals", 9, transversal(3, 3)
    yield "majority", 7, [(x, x) for x in range(128) if bits(x) == 4]
    rng = Random(1994)
    for j in range(36):
        n, t, w = 6 + j % 3, 3 + j % 9, 2 + j % 4
        terms = []
        for _ in range(t):
            m = sum(1 << i for i in rng.sample(range(n), w))
            terms.append((m, m & rng.randrange(1 << n)))
        yield "random-%02d" % j, n, terms

    yield "shared", 10, [(m * 4 + 3, v * 4 + 3) for m, v in disjoint([2] * 4)]
    yield "complete", 10, [(m, m) for m in range(1024) if bits(m) == 4]
    yield "bipartite", 10, [(m, m) for m in range(1024) if bits(m & 31) == 2 and bits(m >> 5) == 2]
    yield (
        "two cores",
        10,
        ([(m | 1, m) for m in (6, 24, 96, 384)] + [(m | 1, m | 1) for m in (12, 48, 192, 768)]),
    )
    for j in range(15):
        w, n = 4 + j % 5, 11
        masks = [sum(1 << i for i in rng.sample(range(n), w)) for _ in range(1 << w)]
        yield "high-%02d" % j, n, [(m, m & rng.randrange(1 << n)) for m in masks]


def root_floor(x, degree):
    check(degree >= 1 and x >= 0, "invalid radical")
    low, high = 0, 1 << ((x.bit_length() + degree - 1) // degree)
    while low + 1 < high:
        mid = (low + high) // 2
        if mid**degree <= x:
            low = mid
        else:
            high = mid
    return low


@lru_cache(maxsize=4096)
def rational_power(x, u, v):
    """Enclose x^(u/v) by adjacent dyadic rationals, with exact endpoints."""
    check(x >= 0, "negative base")
    scale = 1 << 48
    target = Q(x) ** u * scale**v
    y = root_floor(target.numerator // target.denominator, v)
    check(y**v <= target < (y + 1) ** v, "root bracket")
    return Q(y, scale), Q(y + (y**v != target), scale)


def interval_moment(raw, p, precision=32):
    d, e = p.denominator, p.numerator
    size = len(raw)
    low, high = 0, 0
    for x, count in Counter(map(abs, raw)).items():
        num = x**e << (d * precision)
        y = root_floor(num // (size**e), d)
        check(y**d * size**e <= num < (y + 1) ** d * size**e, "moment bracket")
        low += count * y
        high += count * (y + (y**d * size**e != num))
    return Q(low, 1 << precision), Q(high, 1 << precision)


def check_walsh(raw, vals):
    size = len(vals)
    return (
        len(raw) == size
        and sum(x * x for x in raw) == size * sum(y * y for y in vals)
        and walsh(raw) == [size * y for y in vals]
    )


def check_restrictions(values, n, spectrum):
    """Check both fiber means and all individual restricted coefficients."""
    size = 1 << n
    count = 0
    for live in range(size):
        free = subsets(live)
        fixed = subsets((size - 1) ^ live)
        total = [0] * len(free)
        square = [0] * len(free)
        # Transform each parent fiber on the fixed coordinates. Compare
        # with a fresh transform of the truth table on the free coordinates.
        rows = [walsh([spectrum[v | u] for u in fixed]) for v in free]
        for k, z in enumerate(fixed):
            restricted = walsh([values[z | x] for x in free])
            for j, v in enumerate(free):
                lhs = restricted[j] * len(fixed)
                rhs = rows[j][k]
                check(lhs == rhs, "restriction fiber")
                total[j] += lhs
                square[j] += lhs * lhs
                count += 1
        for j, v in enumerate(free):
            check(total[j] == spectrum[v] * len(fixed), "fiber mean")
            check(
                square[j] == sum(spectrum[u | v] ** 2 for u in fixed) * len(fixed),
                "fiber second moment",
            )
    return count


def power_product(weights):
    """Denominator of 2**(mass*entropy) for integer weights."""
    return product_of(x**x for x in weights if x)


def check_entropy_pair(sign, n):
    raw = walsh(sign)
    common = gcd(*raw)
    raw = [x // common for x in raw]
    full_denominator = power_product(x * x for x in raw)
    size = 1 << n
    for i in range(n):
        bit = 1 << i
        pairs = [(raw[s], raw[s | bit]) for s in range(size) if not s & bit]
        # The common gcd reduction takes an identical root of each
        # exponential entropy identity. All laws have equal total mass.
        marg = [a * a + b * b for a, b in pairs]
        children = [[(a + e * b) ** 2 for a, b in pairs] for e in (1, -1)]
        for e in range(2):
            vals = [sign[s | (e * bit)] for s in range(size) if not s & bit]
            check(
                [x * common**2 for x in children[e]] == [4 * a * a for a in walsh(vals)],
                "child energy",
            )
        mass = sum(marg)
        check(all(sum(c) == mass for c in children), "entropy normalization")
        # Clear the common numerator mass**mass. If A, B, C+, C-
        # are the denominators for full, marginal and child laws, the
        # conditional factor is B/A and the squared divergence factor is (C+)(C-)/B**2.
        joint = power_product(marg)
        child = power_product(children[0]) * power_product(children[1])
        cond_num = product_of((a * a + b * b) ** (a * a + b * b) for a, b in pairs)
        cond_den = product_of(power_product([a * a, b * b]) for a, b in pairs)
        check(
            joint * cond_den == full_denominator * cond_num
            and child >= joint**2
            and child * cond_den**2 <= (joint * cond_num) ** 2,
            "one-bit entropy comparison",
        )


def check_examples():
    count = fibers = axes = 0
    for label, n, terms in examples():
        d = truth(n, terms)
        h = [1 - i for i in d]
        f = [2 * i - 1 for i in d]
        a, c = walsh(f), walsh(h)
        width = max(bits(m) for m, v in terms)
        size = 1 << n
        check(check_walsh(a, f) and check_walsh(c, h), "bad Walsh transform")
        check(a == [size - 2 * c[0]] + [-2 * y for y in c[1:]], "sign conversion")
        if label == "bent":
            check(all(v * v == size for v in a), "flat spectrum")
        if label == "address":
            check(sum(x != 0 for x in a) == 16, "address support")
        base = 64 * width
        by_level = [base ** (n - j) for j in range(n + 1)]
        sq_level = [z * (base + 1) ** j for j, z in enumerate(by_level)]
        for spec, bound in [(a, 3), (c, 2)]:
            abs_sum = sum(abs(v) * by_level[bits(s)] for s, v in enumerate(spec))
            energy = sum(v * v * sq_level[bits(s)] for s, v in enumerate(spec))
            check(2 * abs_sum <= bound * size * base**n, "weighted absolute sum")
            check(2 * energy <= bound * size**2 * base**n, "weighted square sum")
        # This stronger candidate is only a finite experiment.
        check(interval_moment(c, 2 - Q(1, 2 * width))[1] <= 1, "finite moment experiment")
        if n <= 6:
            fibers += check_restrictions(f, n, a)
            check_entropy_pair(f, n)
            axes += n
        count += 1
    return count, fibers, axes


def check_half_lift():
    """Test dual hypercontractivity and the discounted two-marginal bound at p=3/2."""
    fibers = matrices = 0
    for _, n, terms in examples():
        if n > 6:
            continue
        h = [1 - u for u in truth(n, terms)]
        size = 1 << n
        c = walsh(h)
        m = [Q(z * z, size * size * (1 << bits(s))) for s, z in enumerate(c)]
        if sum(x > 0 for x in m) <= 1:
            continue
        upper = sum(rational_power(x, 8, 9)[1] for x in m)
        for live in (0, 1, 3, 7, 21, 30, 43, 63):
            free, fixed = subsets(live), subsets((size - 1) ^ live)
            rows = [sum(m[v | u] for u in fixed) for v in free]
            cols = [sum(m[v | u] for v in free) for u in fixed]
            a = sum(rational_power(y, 3, 4)[0] for y in rows)
            b = sum(rational_power(y, 3, 4)[0] for y in cols)
            check(upper**9 <= (a * b) ** 4 * sum(m) ** 2, "marginal Holder")
            matrices += 1
            for v, row in zip(free, rows):
                # The mask on the live coordinates is removed to test dual hypercontractivity itself.
                mixed = walsh([c[v | u] for u in fixed])
                weighted = row * (1 << bits(v))
                if all(x == mixed[0] for x in mixed):
                    check(weighted == Q(mixed[0], size) ** 2, "constant fiber")
                else:
                    lower = sum(
                        (rational_power(Q(abs(x), size), 3, 2)[0] for x in mixed), Q(0)
                    ) / len(fixed)
                    check(weighted**3 <= lower**4, "hypercontractivity")
                fibers += 1
    return matrices, fibers


def spectrum_slice(raw, full, live, *, omit=True):
    """Compute one side of the lift at b=zeta=1/4, optionally omitting samples."""
    other = subsets(full ^ live)
    size = full + 1
    kept_rows = set()
    budget = Q(0)
    loss = Q(0)
    rows = positive = lost = 0
    for v in subsets(live):
        coeffs = [raw[v | u] for u in other]
        mass = sum(x * x for x in coeffs)
        if mass == 0:
            continue
        degree = sum(bits(u) * x * x for u, x in zip(other, coeffs))
        samples = walsh(coeffs)
        y = [x * x for x in samples]
        total = mass * len(other)
        check(sum(y) == total, "row orthogonality")
        # Test the positive log bound directly, using integer powers.
        # Take a common root of the exponentiated log inequality.
        scale = gcd(mass, degree, *y)
        top = [x // scale for x in y if x > mass]
        positive += bool(top)
        check(
            product_of(x**x for x in top)
            <= (mass // scale) ** sum(top) << (len(other) * ((3 * degree + mass) // scale)),
            "positive logarithm",
        )
        good = y
        if omit:
            good = [x for j, x in enumerate(y) if (j + v) % 7 != 3 and (v + 2 * live) % 11 != 9]
        submass = sum(good)
        row = sum(
            (rational_power(Q(x, size * size), 3, 4)[0] for x in good), Q(0)
        ) / len(other)
        if 4 * submass >= 3 * total:
            kept_rows.add(v)
            target = Q(mass, size * size)
            # fourth power of the retained-row inequality, then clear
            # the exponent by testing the stronger floor-discount bound.
            unit = Q(6 * degree + 2 * mass, mass)
            floor = unit.numerator // unit.denominator
            check(row**4 * (1 << floor) >= Q(3, 4) ** 4 * target**3, "retained row")
        else:
            lost += 1
        budget += row
        loss += Q(total - submass, len(other) * size * size)
        rows += 1
    return kept_rows, budget, loss, rows, positive, lost


def lift_bound(ma, mb, degree):
    """Right side of (11) to power 21 for b=zeta=1/4 and lambda=1."""
    require(isinstance(ma, Q), "first slice budget must be rational")
    require(isinstance(mb, Q), "second slice budget must be rational")
    return 16 * (Q(4, 3) * max(ma, mb)) ** 8 * degree**12


def lift_tests():
    matrices = rows = positive = lost = 0
    for name, n, t in examples():
        if n != 6:
            continue
        full = (1 << n) - 1
        raw = walsh([2 * v - 1 for v in truth(n, t)])
        p = [Q(y * y, 1 << (2 * n)) for y in raw]
        degree = sum((1 << bits(s)) * z for s, z in enumerate(p))
        for live in (1, 3, 7, 13, 21, 36, 52, 62):
            other = full ^ live
            a, ma, ea, na, pa, la = spectrum_slice(raw, full, live)
            b, mb, eb, nb, pb, lb = spectrum_slice(raw, full, other)
            keep = [z for s, z in enumerate(p) if s & live in a and s & other in b]
            check(1 - sum(keep) <= 4 * (ea + eb), "omitted mass")
            # lambda=1, b=1/4, a=1/21 in the lift. Both slice moments
            # were rounded down, and the parent was rounded up.
            upper = sum(rational_power(z, 20, 21)[1] for z in keep)
            check(upper**21 <= lift_bound(ma, mb, degree), "two-part retained moment")
            rows += na + nb
            positive += pa + pb
            lost += la + lb
            matrices += 1
    check(positive and lost, "degenerate exceptional-mass tests")
    return matrices, rows, positive, lost


def connected_parts(selection, regions):
    unseen = set(selection)
    out = []
    while unseen:
        part = {min(unseen)}
        overlap = regions[min(part)]
        unseen -= part
        while True:
            new = {i for i in unseen if overlap & regions[i]}
            if not new:
                break
            part |= new
            unseen -= new
            overlap |= union_masks(regions[i] for i in new)
        out.append((tuple(sorted(part)), overlap))
    return out


def centers(component, masks, cutoff):
    chosen = []
    region = 0
    for i in component:
        if bits(masks[i] & ~region) > cutoff:
            chosen.append(i)
            region |= masks[i]
    return chosen, region


def component_checks():
    trials = 0
    for name, n, terms in examples():
        if len(terms) > 7:
            continue
        masks = [m for m, v in terms]
        near = [sum(1 << j for j, y in enumerate(masks) if x & y) for x in masks]
        next2 = [union_masks(near[j] for j in indices(u)) for u in near]
        for cutoff in (0, 1, 2, 3):
            short = union_masks(1 << j for j, x in enumerate(masks) if bits(x) <= cutoff)
            for active in range(1 << len(masks)):
                for comp, _ in connected_parts(indices(active & ~short), masks):
                    chosen, block = centers(comp, masks, cutoff)
                    check(bits(block) > cutoff * len(chosen), "union growth")
                    check(all(bits(masks[i] & ~block) <= cutoff for i in comp), "residual width")
                    check(all(masks[i] & block for i in comp), "domination")
                    # U_i within one graph step of i; i,j at distance <=3
                    # iff the unions of the supports in their closed neighborhoods meet.
                    enlarged = [union_masks(masks[j] for j in indices(v)) for v in near]
                    check(len(connected_parts(chosen, enlarged)) == 1, "cube graph connectivity")
                    if any(near[i] & short for i in comp):
                        check(any(next2[i] & short for i in chosen), "short root")
                    trials += 1
    return trials


def exact_record(terms, mark):
    """Integrate a product over restriction states (*, 0, 1) coordinate by coordinate."""
    required0 = union_masks(m ^ v for m, v in terms)
    required1 = union_masks(v for m, v in terms)
    u, value = mark
    both = required0 & required1
    single = required0 ^ required1
    outside = single & ~u
    # Outside the mark, a conflict forces a star. On the mark evaluate
    # the conditional probability of its value jointly with survival.
    opposed = ((required0 & value) | (required1 & (u ^ value))) & u
    single_bits = bits(outside)
    exponent = 2 * single_bits + bits(both & ~u) + bits(u) + bits(opposed)
    return Q(3**single_bits, 1 << exponent)


def record_checks():
    cases = 0
    for w in (512, 640):
        for length in (6, 18):
            for flip in (False, True):
                terms = []
                for i in range(length):
                    start = i * (w - 1)
                    mask = ((1 << w) - 1) << start
                    val = mask ^ ((1 << start) if i and flip else 0)
                    terms.append((mask, val))
                masks = [m for m, v in terms]
                chosen, block = centers(range(length), masks, 128)
                s = bits(block)
                check(len(chosen) == length and s > 128 * length, "path centers")
                # D=4 also permits a short one-bit term touching the first long term.
                check(s > 16 * 128, "first kind size")
                prob = exact_record(terms, (0, 0))
                check(
                    prob
                    == Q(3, 4) ** (s - (length - 1) * flip) * Q(1, 2) ** ((length - 1) * flip),
                    "path probability",
                )
                check(prob**3 * (1 << s) <= 1, "survival discount")
                if length == 18:
                    check(s > 16 * w, "second kind size")
                    for term in terms:
                        expectation = exact_record(terms, term)
                        check(expectation <= Q(3, 4) ** (s - w) * Q(1, 1 << w), "marked survival")
                cases += 1
    # Independently enumerate all restriction states for small signed systems.
    for _, n, terms in examples():
        if n != 6:
            continue
        terms = terms[:4]
        marks = [(0, 0)] + terms
        # Every conditional probability has denominator dividing 4**n.
        # Enumerate each restriction once for the common survival event.
        sums = [0] * len(marks)
        for live in range(1 << n):
            for z in subsets(((1 << n) - 1) ^ live):
                if all(((z ^ v) & m & ~live) == 0 for m, v in terms):
                    for i, (mask, _) in enumerate(marks):
                        sums[i] += 1 << bits(live & ~mask)
        for mark, numer in zip(marks, sums):
            check(Q(numer, 4**n) == exact_record(terms, mark), "marked product formula")
            cases += 1
    return cases


def useful_checks():
    tests = 0
    for _, n, terms in examples():
        if n != 6:
            continue
        npoints = 1 << n
        hit = [
            next((i for i, (m, v) in enumerate(terms) if x & m == v), -1) for x in range(npoints)
        ]
        useful_mass = 0
        for free in range(npoints):
            for z in subsets((npoints - 1) ^ free):
                starts = {hit[z | x] for x in subsets(free)} - {-1}
                useful_mass += (1 << bits(free)) * len(starts)
                for i in starts:
                    m, v = terms[i]
                    stars = free & m
                    fixed = z | (v & stars)
                    new_free = free ^ stars
                    j = next(
                        (
                            j
                            for j, (u, a) in enumerate(terms)
                            if u & new_free == 0 and fixed & u == a
                        ),
                        -1,
                    )
                    check(
                        i == j and fixed & ~stars == z and (new_free | stars) == free,
                        "useful rule decoding",
                    )
                    tests += 1
        width = max(bits(m) for m, _ in terms)
        check(useful_mass <= 3**width * 4**n, "useful mass at half")
    return tests


def constants():
    for a in range(1, 65):
        d = 1 << a
        check(Q(d**3, 2 ** (64 * a)) * Q(1, d**8) / (1 - Q(1, d**2)) <= 1, "first kind total")
        check(Q(2 * d**2, d**16) / (1 - Q(1, d**10)) <= 1, "second kind total")
        check(2 * d**3 <= d**16, "conditional errors")
        check(49 * d <= 2 * (d**10 - 7), "cluster sum")
        check(d**17 + 64 * d <= d**18 and 3 * 18 <= 64, "residual size")
        check(3**35 <= 2**64, "exponential budget")
        check(3 * d ** (19 * 64) * 2**64 * d ** (8 * 64) <= d ** (30 * 64), "code budget")
    return 64


def codegree(t, r):
    count = defaultdict(int)
    for m, _ in t:
        for z in fixed_size(m, r):
            count[z] += 1
    return max([1] + list(count.values()))


def weights(t, r, scale):
    """Signed extension sums multiplied by a common power of two."""
    totals = defaultdict(int)
    for m, v in t:
        for j in range(min(r, bits(m) + 1)):
            for z in fixed_size(m, j):
                totals[z, z & v] += scale >> (bits(m) - j)
    return totals


def test_cores():
    pairs = laws = 0
    for name, n, t in examples():
        if n > 7:
            continue
        for r in (2, 3, 4):
            cap = codegree(t, r)
            scale = 1 << n
            signed = weights(t, r, scale)
            for (a, v), mass in list(signed.items()):
                j = bits(a)
                tails = [(u ^ a, b & ~a) for u, b in t if u & a == a and b & a == v]
                check(mass == sum(scale >> bits(z) for z, _ in tails), "core mass")
                for m, x in tails[:5]:
                    total = 0
                    for u, y in tails:
                        # Overlap in independent *signed* literal coordinates.
                        shared = m & u & ~(x ^ y)
                        if shared:
                            total += scale >> bits(u ^ shared)
                    bound = choose(bits(m), r - j) * cap * scale
                    for i in range(1, r - j):
                        bound += sum(signed[a | z, v | (x & z)] for z in fixed_size(m, i))
                    check(total <= bound, "signed extension bound")
                    pairs += 1
        if n != 6:
            continue
        # Each coordinate pair changes from complementary to independent bits.
        # Count the no-hit probability by inclusion-exclusion, using at most 6 terms.
        for batch in (t[:6], t[-4:]):
            previous = Q(0)
            for d in range(n + 1):
                free = (1 << d) - 1
                nohit = Q(0)
                for sub in range(1 << len(batch)):
                    zero = union_masks(batch[i][0] ^ batch[i][1] for i in indices(sub))
                    one = union_masks(batch[i][1] for i in indices(sub))
                    if not zero & one & ~free:
                        nohit += Q((-1) ** bits(sub), 1 << (bits(zero) + bits(one)))
                if not d:
                    check(
                        nohit == 1 - Q(sum(truth(n, batch)), 1 << n), "actual no-hit probability"
                    )
                check(previous <= nohit <= 1, "independent literal upper bound")
                previous = nohit
                laws += 1
    # Real dense signed cores at the replacement threshold.
    for r in (2, 3, 4):
        for p0 in (1, 3, 7):
            w = r
            count = 64 * w * p0 + 2
            gate = (1 << (r - 1)) - 1
            t = [
                (gate | (1 << (r - 1 + j)), (gate & 5) | ((j & 1) << (r - 1 + j)))
                for j in range(count)
            ]
            check(codegree(t, r) == 1 and Q(count, 2) > 32 * w * p0, "maximal dense core")
            check(Q(1, 1 << count) <= Q(1, 9**p0), "petal failure bound")
            theta = Q(4 * p0, 32 * w * p0)
            check(theta <= 1 and theta <= Q(1, 2), "activated event bound")
    return pairs, laws


def star_tests():
    extensions = moments = splits = 0
    for name, n, t in examples():
        if n > 8 and name not in ("tribes", "petals", "transversals"):
            continue
        full = (1 << n) - 1
        extensions_by_bit = {}
        for r in (2, 3, 4):
            cap = codegree(t, r)
            # Scale all extension weights by 4**n. The exact survival
            # table no longer needs rational arithmetic in the inner loop.
            scale = 4**n
            cost = [3**i * 4 ** (n - i) for i in range(n + 1)]
            power_table = [cost[bits(z)] for z in range(full + 1)]
            data = defaultdict(int)
            for mask, _ in t:
                for h in range(min(r, bits(mask) + 1)):
                    for subset in fixed_size(mask, h):
                        data[subset] += cost[bits(mask) - h]

            heavy = union_masks(z for z, x in data.items() if z and x > scale * cap)
            light = full ^ heavy
            count = sum(bits(m & heavy) >= r for m, y in t)
            check(count <= cap * choose(bits(heavy), r), "heavy projection")
            hmax = sum(choose(bits(heavy), j) * (1 << j) for j in range(r))
            short = {(m & heavy, y & heavy) for m, y in t if bits(m & heavy) < r}
            check(len(short) <= hmax, "projected short terms")
            splits += 1
            for j in indices(full):
                bit = 1 << j
                star = [(m, y) for m, y in t if m & bit]
                local = max([cap * scale] + [cost for z, cost in data.items() if z & bit])
                check(not bit & light or local == cap * scale, "light variable")
                if not star:
                    continue
                # Subset sums over the smaller exact intersection classes.
                smaller = [data[bit | z] if bits(z) < r - 1 else 0 for z in range(full + 1)]
                for h in indices(full ^ bit):
                    b = 1 << h
                    for z in subsets(full ^ bit ^ b):
                        smaller[z | b] += smaller[z]

                # Survival does not depend on the order r of the cap.
                if bit not in extensions_by_bit:
                    extensions_by_bit[bit] = [
                        (z, bits(z), sum(power_table[m & ~(bit | z)] for m, _ in star))
                        for z in subsets(full ^ bit)
                    ]
                extra = [cap * scale * choose(h, r - 1) for h in range(n + 1)]
                limit = [local * (1 + h) ** (r - 1) for h in range(n + 1)]
                for add, h, nxt in extensions_by_bit[bit]:
                    upper = smaller[add] + extra[h]
                    check(nxt <= upper <= limit[h], "star extension")
                    extensions += 1
                if n != 6 or len(star) > 8 or r != 2:
                    continue
                # A third moment via ordered triples, including repetitions,
                # compared to direct restriction enumeration.
                exact = 0
                for live in subsets(full ^ bit):
                    mask = full ^ (live | bit)
                    for z in subsets(mask):
                        surv = sum((y ^ z) & m & mask == 0 for m, y in star)
                        exact += surv**3 << bits(live)
                strips = [(m ^ bit, y & ~bit) for m, y in star]
                val = sum(exact_record(row, (0, 0)) for row in product(strips, repeat=3))
                check(
                    Q(exact, 4 ** (n - 1)) == val and val * scale**3 <= (local * (1 + 3 * n)) ** 3,
                    "star power",
                )
                moments += 1
    return extensions, moments, splits


def parameters():
    total = 0
    for r in (2, 3, 4, 8, 17, 41, 128, 256):
        depth = (256 * r - 1).bit_length()
        m = 1 << depth
        for s in (1, 32, 2048, 1 << 16, 1 << 26):
            for e in (1, 8, 96, 1024, 1 << 18):
                w = 8 * s
                ell = e + 100 + 8 * (depth + 1) ** 2
                p0 = 1024 * (s + ell + r)
                check(17 * (8 * (depth + 1)) ** depth <= 1 << (ell - e - 30), "lift loss")
                check(128 * (s + e) + w.bit_length() + ell <= p0, "union loss")
                check(256 * r <= m < 512 * r and 32 * r * w <= m * s, "color scale")
                # exact dyadic recurrence and its unrolling
                val = 17
                for j in reversed(range(depth)):
                    val = 2 * val + 1 + 12 * 256 * (1 + Q(w, 1 << j))
                check(
                    val == m * 17 + (m - 1) * (1 + 12 * 256) + 12 * 256 * w * depth,
                    "reciprocal exponent",
                )
                # Add the core threshold sum after clearing its common
                # denominator. Advance binomial coefficients by their ratio.
                base = 32 * w * p0
                coeff = 1
                numer = 0
                for j in range(1, min(w, r) + 1):
                    coeff = coeff * (w - j + 1) // j
                    numer = numer * base + coeff
                check(numer * 16 * p0 <= base ** min(w, r), "core threshold")
                total += 1
    return total


def affine_tests():
    cases = pairs = 0
    for q in (5, 7, 11, 13, 17):
        w = (q * q).bit_length() - 1
        t = []
        for a, b in product(range(q), repeat=2):
            mask = sum(1 << (z * q + (a * z + b) % q) for z in range(w))
            t.append((mask, mask))
        check(
            len(set(t)) == q * q and codegree(t, 2) == 1 and codegree(t, 1) == q,
            "affine incidences",
        )
        check(
            all(sum(1 for mask, _ in t if mask & (1 << j)) == q for j in range(q * w)),
            "affine point multiplicities",
        )
        mean = Q(len(t), 1 << w)
        joint = 0
        for (u, _), (v, _) in combinations(t, 2):
            check(bits(u & v) <= 1, "two common affine cells")
            joint += 1 << (2 * w - bits(u | v))
            pairs += 1
        check(
            1 <= mean < 2 and mean + 2 * Q(joint, 1 << (2 * w)) <= mean + 2 * mean**2,
            "affine hit count",
        )
        cases += 1
    return cases, pairs


def law(n, w, pos):
    return [(m, v) for m in fixed_size((1 << n) - 1, w) for v in fixed_size(m, pos)]


def hit_poly(n, w, pos):
    return [
        Q(choose(bits(x), pos) * choose(n - bits(x), w - pos), choose(n, w) * choose(w, pos))
        for x in range(1 << n)
    ]


def best(raw, m):
    return sum(sorted((v * v for v in raw), reverse=True)[m:])


def saturation_tests():
    draws = counts = replacements = 0
    for n, w, pos in ((4, 2, 2), (4, 2, 1), (5, 3, 0), (5, 3, 1)):
        ts = law(n, w, pos)
        alpha = hit_poly(n, w, pos)
        for x, p in enumerate(alpha):
            miss = sum((m & x) != v for m, v in ts)
            check(Q(miss, len(ts)) == 1 - p, "symmetric hit law")
            for t in (1, 2, len(ts) // 2, len(ts) - 1, len(ts)):
                p0 = Q(choose(miss, t), choose(len(ts), t))
                check(p0 <= (1 - p) ** t, "sampling without replacement")
                draws += 1
    for w in (1, 2, 3, 4, 8, 16):
        n = 16 * w
        for pos in (0, w // 2, w):
            denominator = choose(n, w) * choose(w, pos)
            for u in range(n // 4, 3 * n // 4 + 1):
                hit = choose(u, pos) * choose(n - u, w - pos)
                check(hit * 8**w >= denominator, "central hit minimum")
                counts += 1
        for a in (1, 3, 17, 64):
            t = a * 8**w
            check(
                sum(choose(t, j) for j in range(a + 1)) <= 1 << ((3 * w + 2) * a),
                "index sets when term count is large",
            )
    # Conditional on an input, term hits are independent Bernoulli variables.
    for t in (1, 2, 8, 65, 320):
        for p in (Q(0), Q(1, 8), Q(1, 2), Q(5, 6), Q(1)):
            only = t * p * (1 - p) ** (t - 1)
            deletes = only * (1 - p)
            adds = (1 - p) ** t * t * p
            check(deletes == adds and adds + deletes <= 2, "summed resampling cost")
            replacements += 1
    # Count changes directly for all old/new pairs in an overlapping model.
    ts = law(3, 2, 2)
    values = [truth(3, [term]) for term in ts]
    for t in (2, 5, 7):
        plus = minus = 0
        for row in product(range(len(ts)), repeat=t):
            for x in range(8):
                hits = sum(values[v][x] for v in row)
                for v in row:
                    for y in values:
                        delta = (hits - values[v][x] + y[x] > 0) - (hits > 0)
                        plus += delta > 0
                        minus += delta < 0
        check(0 < plus == minus <= 8 * len(ts) ** (t + 1), "resampling symmetry")
        replacements += 1
    return draws, counts, replacements


def mixed_tests():
    cases = lists = 0
    for n, config in [(3, ((1, 1), (2, 0), (2, 1))), (4, ((2, 2), (3, 1), (4, 3)))]:
        alpha = [hit_poly(n, w, pos) for w, pos in config]
        tables = [[truth(n, [term]) for term in law(n, w, pos)] for w, pos in config]
        total = product_of(len(t) for t in tables)
        for x in range(1 << n):
            z = [a[x] for a in alpha]
            mass = Q(0)
            for j in range(len(config) + 1):
                top = sum(product_of(z[i] for i in J) for J in combinations(range(len(config)), j))
                check(top * product_of(range(1, j + 1)) <= sum(z) ** j, "elementary symmetric sum")
                for J in combinations(range(len(config)), j):
                    mass += 2**j * product_of(
                        p * (1 - p) if i in J else (1 - p) ** 2 for i, p in enumerate(z)
                    )
            check(mass == product_of(1 - p * p for p in z) <= 1, "mixed second moments")
            cases += 1
            numer = [int(a[x] * len(t)) for a, t in zip(alpha, tables)]
            for row in product(*tables):
                value = sum(
                    product_of(
                        (h - len(tab) * v[x]) if (1 << i) & mask else (len(tab) - h)
                        for i, (tab, h, v) in enumerate(zip(tables, numer, row))
                    )
                    for mask in range(1 << len(row))
                )
                check(
                    value == total * product_of(1 - v[x] for v in row), "mixed centered identity"
                )
                lists += 1
    return cases, lists


def resampling_tests():
    trials = variances = 0
    for n, w, pos in [(3, 2, 2), (3, 2, 1), (4, 2, 2)]:
        t = 1 << w
        cube = 1 << n
        terms = law(n, w, pos)
        size = len(terms)
        table = [truth(n, [term]) for term in terms]
        alpha = hit_poly(n, w, pos)
        check(
            all(Q(sum(a[x] for a in table), size) == alpha[x] for x in range(cube)),
            "hit polynomial",
        )
        errors = {}
        hits = [sum(a[x] for a in table) for x in range(cube)]
        for hit in hits:
            check(
                sum(
                    choose(t, j) * 2**j * (size - hit) ** (2 * (t - j)) * (hit * (size - hit)) ** j
                    for j in range(t + 1)
                )
                == (size * size - hit * hit) ** t,
                "weighted orthogonality",
            )
        # The entire centered sum at an input is determined by its hit
        # count in the population and the ordered list of realized hits.
        expansions = {}
        for row in product(range(size), repeat=t):
            vals = []
            for x, hit in enumerate(hits):
                outcome = tuple(table[i][x] for i in row)
                val = product_of(1 - y for y in outcome)
                vals.append(val)
                key = (hit, outcome)
                if key not in expansions:
                    v = [hit - size * y for y in outcome]
                    expansions[key] = sum(
                        (size - hit) ** (t - bits(j)) * product_of(v[i] for i in indices(j))
                        for j in range(1 << t)
                    )
                check(expansions[key] == val * size**t, "centered expansion")
            errors[row] = best(walsh([1 - 2 * y for y in vals]), 3)
            trials += 1
        length = len(errors)
        variance = (
            Q(sum(a * a for a in errors.values()), length) - Q(sum(errors.values()), length) ** 2
        )
        bound = sum(
            max(0, errors[row[:i] + (a,) + row[i + 1 :]] - val) ** 2
            for row, val in errors.items()
            for i in range(t)
            for a in range(size)
        )
        check(0 < variance <= Q(bound, length * size), "resampling variance")
        variances += 1
    return trials, variances


def pair_projection_tests():
    trials = swaps = nonzero = 0
    for n, w, pos in [(4, 2, 2), (4, 2, 1), (4, 3, 3)]:
        # j=2 in the mixed-sign case would duplicate the swap and tail checks.
        ts = law(n, w, pos)
        ns = len(ts)
        size = 1 << n
        t = 1 << w
        alpha = hit_poly(n, w, pos)
        table = [truth(n, [term]) for term in ts]
        for j in range(1, 2 if pos != w else 3):
            weights = [int((1 - x) ** (t - j) * ns ** (t - j)) for x in alpha]
            second = [0] * size
            tails = [0, 0]
            derivative = [0, 0]
            for row in product(range(ns), repeat=2 * j):
                u = union_masks(ts[i][0] for i in row)
                delta = [
                    product_of(table[a][x] - table[b][x] for a, b in zip(row[::2], row[1::2]))
                    for x in range(size)
                ]
                raw = walsh([x * y for x, y in zip(delta, weights)])
                for x in range(size):
                    second[x] += delta[x] ** 2
                for k in (1, 2):
                    tails[k - 1] += sum(y * y for s, y in enumerate(raw) if bits(s & ~u) >= k)
                    derivative[k - 1] += sum(
                        y * y * choose(bits(s & ~u), k) for s, y in enumerate(raw)
                    )
                if trials % 11 == 0:
                    for q in range(j):
                        z = list(row)
                        z[2 * q], z[2 * q + 1] = z[2 * q + 1], z[2 * q]
                        swap = walsh(
                            [
                                weights[x]
                                * product_of(
                                    table[a][x] - table[b][x] for a, b in zip(z[::2], z[1::2])
                                )
                                for x in range(size)
                            ]
                        )
                        u2 = union_masks(ts[i][0] for i in z)
                        check(u2 == u and swap == [-v for v in raw], "swap symmetry")
                        swaps += 1
                trials += 1
            for x, p in enumerate(alpha):
                check(second[x] == ns ** (2 * j) * (2 * p * (1 - p)) ** j, "pair second moment")
            for k in (1, 2):
                after = 0
                for mask in fixed_size(size - 1, k):
                    for base in subsets((size - 1) ^ mask):
                        diff = sum((-1) ** bits(y) * weights[base | y] for y in subsets(mask))
                        # Compare after multiplying by cube size squared and 4**k.
                        after += diff * diff * sum(second[base | y] for y in subsets(mask))
                check(
                    (tails[k - 1] << (2 * k)) <= (derivative[k - 1] << (2 * k)) <= size * after,
                    "outside derivative inequality",
                )
                nonzero += tails[k - 1] > 0
    check(nonzero > 0, "no nontrivial outside projection")
    return trials, swaps, nonzero


def finite_differences():
    tests = 0
    for w in (2, 3, 4, 6, 8, 12):
        n = w * w
        for pos in (0, w // 2, w):
            norm = choose(n, w) * choose(w, pos)
            # Keep a common denominator norm**(t-j) throughout each difference.
            misses = [norm - choose(x, pos) * choose(n - x, w - pos) for x in range(n + 1)]
            # A smaller term count keeps powers short. This identity holds for any t.
            t = min(1 << w, 16)
            for j in range(3):
                v = [z ** (t - j) for z in misses]
                y = list(v)
                for k in range(1, min(n, 6) + 1):
                    y = [b - a for a, b in zip(y, y[1:])]
                    for base, z in enumerate(y):
                        direct = sum(
                            (-1) ** (k - i) * choose(k, i) * v[base + i] for i in range(k + 1)
                        )
                        check(direct == z, "symmetric difference")
                        tests += 1
    # The disk estimate (1+1/(64w))**w < 5/4.
    for w in (1, 2, 3, 16, 63, 97, 1024):
        check(4 * (64 * w + 1) ** w < 5 * (64 * w) ** w, "disk product")
    return tests


def planted_tests():
    masks = laws = 0
    for k in (1, 2, 3, 4):
        n = 2 * k
        # Bit x of a truth-table word represents starting point x.
        universe = (1 << (1 << n)) - 1
        columns = [sum(1 << x for x in range(1 << n) if x & (1 << i)) for i in range(n)]

        def matches(mask, value):
            word = universe
            for i in indices(mask):
                word &= columns[i] if value & (1 << i) else ~columns[i]
            return word

        for m in range(1 << n):
            for value in {0, m, m & 85}:
                old = matches(m, value)
                gain = 0
                for j in range(k):
                    forced = 3 << (2 * j)
                    if m & forced == value & forced:
                        gain += bits(matches(m & ~forced, value) & ~old)
                check(gain <= 1 << n, "plant gain")
                masks += 1
    for m, k in ((2, 2), (2, 4), (4, 2), (4, 4), (8, 16), (64, 64)):
        p = Q(1, m * k)
        miss = (1 - p) ** k
        clean = miss * ((1 + miss) / 2) ** (m - 1)
        second = 2 * m * k * p + 2 * m * k * (k - 1) * p * p + m * (m - 1) * k * k * p * p
        check(clean >= Q(1, 2) - Q(1, m) and second <= 8, "planted density")
        laws += 1
    d = Q(1, 1024)
    check((Q(1, 4) - 2 * d) ** 2 > 32 * d, "disagreement constant")
    return masks, laws


def edge_tests():
    tests = 0
    for w in (2, 4, 8, 16, 32, 64, 128):
        n = w * w
        overlap = sum(
            Q(choose(w, k) * choose(n - w, w - k) * 2**k, choose(n, w)) for k in range(w + 1)
        )
        check(overlap <= (1 + Q(w, n)) ** w <= 3, "random intersections")
        k = 1 << (w // 2)
        check(k * Q(3, 4) ** w > 1 and Q(k, 1 << w) <= Q(1, 2), "survival vs completion")
        # Two numerical weights in the synthetic non-Boolean example.
        check(
            1 + 64**w <= 2 * 64**w and (64 * w + 1) ** w <= 3 * (64 * w) ** w, "level experiment"
        )
        tests += 1
    return tests


def check_tribes():
    total = 0
    for w, t in ((1, 2), (2, 4), (3, 3), (3, 4)):
        n = t * w
        size = 1 << n
        f = [2 * x - 1 for x in truth(n, disjoint([w] * t))]
        spec = walsh(f)
        masses = [0] * (t + 1)
        m = 1 << w
        for s, v in enumerate(spec):
            j = sum(bool(s & mask) for mask, _ in disjoint([w] * t))
            val = 2 * (m - 1) ** (t - j)
            check(abs(v) == (val if j else abs(size - val)), "Tribes coefficient")
            masses[j] += v * v
        for j in range(1, t + 1):
            check(masses[j] == 4 * choose(t, j) * (m - 1) ** (2 * t - j), "Tribes mass")
        total += 1
    for p, w in ((Q(1), 8), (Q(3, 2), 16), (Q(19, 10), 80)):
        # m_w(p) >= 1 + 2^(-w) * ((1-2^(-w))*2^8-2) for these choices.
        m = 1 << w
        check((2 - p) * w == 8 and (m - 1) * 256 > 128 * m + 2 * m, "fixed p growth")
    return total


def lower_layers():
    # Exact counts for the sparse-accuracy lower bound with t=w*2^w.
    count = 0
    for w in range(1, 11):
        m, t = 1 << w, w << w
        layer = choose(t, w) * (m - 1) ** w
        mass_num = layer * 4 * (m - 1) ** (2 * (t - w))
        check(layer >= (m * (m - 1)) ** w, "sparse layer cardinality")
        check(mass_num << (4 * w) >= 4 * m ** (2 * t), "sparse layer energy")
        count += 1
    return count


def spread_checks():
    pairs = 0
    for w, b in ((2, 2), (3, 2), (2, 3), (3, 3)):
        n = w * b
        trans = [mask for mask, _ in transversal(w, b)]
        first = [next((t for t in trans if t & z == t), 0) for z in range(1 << n)]
        check(sum(bool(i) for i in first) == ((1 << b) - 1) ** w, "hit probability")
        groups = disjoint([b] * w)
        prod = [(-1) ** sum(x & m == 0 for m, v in groups) for x in range(1 << n)]
        spectrum = walsh(prod)
        check(all(abs(spectrum[t]) == 1 << w for t in trans), "transversal amplitudes")
        for x in trans:
            for y in range(1 << n):
                a = first[x | y]
                frag = a & ~y
                check(frag & ~x == 0 and first[frag | y] == a, "fragment reconstruction")
                pairs += 1
    return pairs


def active_record(active, regions, root, freq, parts_cache, walk_cache):
    """Encode a family by the roots touching the short part and the remaining seeds."""
    if active not in parts_cache:
        parts_cache[active] = connected_parts(active, regions)
    parts = parts_cache[active]
    first = sorted((min(i for i in c if regions[i] & root), c) for c, u in parts if u & root)
    covered = root
    seeds = []
    for start, c in first:
        covered |= union_masks(regions[i] for i in c)
    while freq & ~covered:
        bit = (freq & ~covered) & -(freq & ~covered)
        hits = [(c, u) for c, u in parts if u & bit]
        check(len(hits) == 1, "ambiguous component")
        c, region = hits[0]
        seeds.append((next(i for i in c if regions[i] & bit), c))
        covered |= region
    check(len(first) + len(seeds) == len(parts), "invisible component")
    walks = []
    for start, c in first + seeds:
        if (start, c) in walk_cache:
            walks.append(walk_cache[start, c])
            continue
        visited = set()
        walk = []

        def visit(i):
            visited.add(i)
            for j in c:
                if j not in visited and regions[i] & regions[j]:
                    walk.append(j)
                    visit(j)
                    walk.append(i)

        visit(start)
        check(len(walk) == 2 * (len(c) - 1), "spanning walk")
        walk_cache[start, c] = tuple(walk)
        walks.append(tuple(walk))
    return (tuple(i for i, c in first), tuple(i for i, c in seeds), tuple(walks))


def check_expansion(n, terms, cutoff, order):
    """The algebraic expansion works even below the asymptotic width cutoff."""
    size = 1 << n
    short = [t for t in terms if bits(t[0]) < cutoff]
    long = [t for t in terms if bits(t[0]) >= cutoff]
    masks = [m for m, v in long]
    root = union_masks(m for m, v in short)
    base = [1 - a for a in truth(n, short)]
    near = [[j for j in range(i) if masks[i] & masks[j]] for i in range(len(long))]
    regions = [m | union_masks(masks[j] for j in near[i]) for i, m in enumerate(masks)]
    winners, z = [], []
    for x in range(size):
        hit = [x & m == v for m, v in long]
        win = sum(1 << i for i, yes in enumerate(hit) if yes and not any(hit[j] for j in near[i]))
        check(bool(win) == any(hit), "lost union")
        check(
            all(masks[i] & masks[j] == 0 for i, j in combinations(indices(win), 2)),
            "winners intersect",
        )
        winners.append(win)
        z.append(bits(win))
    mixed = [
        base[x] * sum((-1) ** j * choose(z[x], j) for j in range(order + 1)) for x in range(size)
    ]
    h = [1 - y for y in truth(n, terms)]
    check(
        sum((a - b) ** 2 for a, b in zip(h, mixed)) * (1 << order) <= sum(8**j for j in z),
        "Bonferroni tail",
    )
    grouped = [0] * size
    active_points, totals, active_coeffs = {}, {}, {}
    codes, parts_cache, walk_cache = {}, {}, {}
    checks = 0
    for count in range(min(order, len(long)) + 1):
        for selection in combinations(range(len(long)), count):
            m = sum(1 << i for i in selection)
            vals = [win & m == m for win in winners]
            if not any(vals):
                continue
            width = sum(bits(masks[i]) for i in selection)
            check(sum(vals) << width <= size, "component probability")
            target = walsh([v * b for v, b in zip(vals, base)])
            parts = connected_parts(selection, regions)
            for s, coeff in enumerate(target):
                if coeff == 0:
                    continue
                live, idle = [], []
                for c, region in parts:
                    (live if region & (s | root) else idle).extend(c)
                active = tuple(sorted(live))
                record = (s, active_record(active, regions, root, s, parts_cache, walk_cache))
                check(codes.setdefault(record, active) == active, "code collision")
                a = sum(1 << i for i in live)
                b = m ^ a
                if a not in active_points:
                    active_points[a] = [
                        x for x, win in enumerate(winners) if base[x] and win & a == a
                    ]
                if b not in totals:
                    totals[b] = sum(win & b == b for win in winners)
                if (a, s) not in active_coeffs:
                    active_coeffs[a, s] = sum(1 - 2 * (bits(x & s) % 2) for x in active_points[a])
                scalar = active_coeffs[a, s] * totals[b]
                check(scalar == size * coeff, "inactive factorization")
                grouped[s] += (-1) ** count * scalar
                checks += 1
    check(grouped == [size * z for z in walsh(mixed)], "truncated sum")
    return checks


def extra_local_tests():
    # Core clauses have both signs, disconnected components, and root contacts.
    specimens = [
        (8, [(1, 1), (3, 0), (6, 6), (12, 4), (48, 48), (192, 64)]),
        (10, disjoint([2] * 5)),
        (9, [(1 | (6 << (2 * i)), 1) for i in range(4)]),
        (8, [(3 << i, (i % 4) << i) for i in range(7)]),
    ]
    total = 0
    cases = 0
    for n, t in specimens:
        for order in range(4):
            total += check_expansion(n, t, 2, order)
            cases += 1
    for name, n, t in examples():
        if name.startswith("random") or name in {"address", "read-once", "tribes", "petals"}:
            total += check_expansion(n, t, 2, 3)
            cases += 1
    return cases, total


def large_cases():
    """Sum over the all-true flags of disjoint private blocks and shared bits."""
    tested = 0
    for length in (128, 192, 256):
        for shape in ("star", "path", "pairs", "independent"):
            for reverse in (False, True):
                count = 5
                shared = {
                    "star": [1] * count,
                    "path": [1, 3, 6, 12, 8],
                    "pairs": [1, 1, 2, 2, 0],
                    "independent": [0] * count,
                }[shape]
                signs = [(j % 3) & s for j, s in enumerate(shared)]
                private = [length - bits(s) for s in shared]
                if reverse:
                    shared.reverse()
                    signs.reverse()
                    private.reverse()
                meet = [[i for i in range(j) if shared[i] & shared[j]] for j in range(count)]
                # Every term also has its own private block.
                degree = max(
                    1 + sum(bool(x & y) for i, y in enumerate(shared) if i != j)
                    for j, x in enumerate(shared)
                )
                a = max(1, (degree - 1).bit_length())
                check(length >= 16 * a, "below long threshold")
                support_bits = bits(union_masks(shared))
                size = 1 << (sum(private) + support_bits)
                missing = 0
                q = [0] * count
                first = [0] * count
                avoided = [0] * count
                mgf = 0
                for flag in range(1 << count):
                    mass = 1
                    for i, j in enumerate(private):
                        if not flag & (1 << i):
                            mass *= (1 << j) - 1
                    for x in range(1 << support_bits):
                        event = [
                            bool(flag & (1 << i)) and x & shared[i] == signs[i]
                            for i in range(count)
                        ]
                        selected = [
                            yes and not any(event[j] for j in meet[i])
                            for i, yes in enumerate(event)
                        ]
                        check(any(event) == any(selected), "compressed union")
                        missing += mass * (not any(event))
                        mgf += mass * (8 ** sum(selected))
                        for i in range(count):
                            q[i] += mass * selected[i]
                            avoided[i] += mass * (not any(event[:i]))
                            first[i] += mass * (event[i] and not any(event[:i]))
                check(2 * missing >= size, "degenerate density")
                check(sum(q) <= 2 * size and mgf <= 2 * size, "compressed moment")
                for i in range(count):
                    check(
                        Q(q[i], size)
                        <= Q(first[i], avoided[i]) + Q(2 * degree**2, 1 << (2 * length)),
                        "conditional avoidance",
                    )
                tested += 1
    return tested


def valid_record(t, chosen, cutoff, union, prob):
    if not chosen or len(set(chosen)) != len(chosen):
        return False
    if any(j < 0 or j >= len(t) for j in chosen):
        return False
    masks = [m for m, v in t]
    actual, block = centers(range(len(t)), masks, cutoff)
    terms = [t[j] for j in chosen]
    return (
        chosen == actual
        and block == union
        and bits(block) > cutoff * len(chosen)
        and exact_record(terms, (0, 0)) == prob
    )


def controls():
    rejected = []

    def reject(name, ok):
        if ok:
            raise ValueError("accepted faulty certificate: " + name)
        rejected.append(name)

    v = [2 * x - 1 for x in truth(2, [(3, 3)])]
    raw = walsh(v)
    corrupt = raw[:]
    corrupt[1] *= -1
    check(sum(y * y for y in corrupt) == sum(y * y for y in raw), "energy control")
    reject("spectral sign changed", check_walsh(corrupt, v))
    reject("wrong squared spectrum", check_walsh(raw[:-1] + [0], v))
    reject("truncated coefficient list", check_walsh(raw[:-1], v))
    reject("one atom captures three quarters", max(y * y for y in raw) * 4 >= 3 * 16)
    h = walsh([1 - x for x in truth(9, disjoint([3] * 3))])
    reject("Tribes endpoint", interval_moment(h, Q(5, 3))[0] <= 1)
    reject("transversal half hit", 2 * 7**8 >= 8**8)
    reject("transversal low read", codegree(transversal(4, 3), 1) <= 8)
    t = [(7, 7), (28, 24), (112, 112)]
    J, region = centers(range(3), [m for m, v in t], 1)
    prob = exact_record(t, (0, 0))
    check(valid_record(t, J, 1, region, prob), "reference record")
    reject("wrong survival", valid_record(t, J, 1, region, Q(3, 4) ** 7))
    reject("bad union", valid_record(t, J, 1, region ^ 8, prob))
    reject("missed center", valid_record(t, J[:-1], 1, region, prob))
    reject("repeated center", valid_record(t, J + J[:1], 1, region, prob))
    reject("shared survivor independence", exact_record([(3, 3), (5, 5)], (0, 0)) == Q(3, 4) ** 4)
    reject("opposed survival independence", exact_record([(1, 1), (1, 0)], (0, 0)) == Q(3, 4) ** 2)
    reject(
        "survival means conditional hit",
        (1 << 32) * Q(3, 4) ** 64 <= 1 or Q(1 << 32, 1 << 64) >= Q(1, 2),
    )
    reject("tiny codegree certificate", codegree([(7, 3), (11, 3)], 2) <= 1)
    reject(
        "drop the largest intersection class",
        sum(Q(3, 4) ** bits(m & ~7) for m, z in [(7, 7), (11, 11)])
        <= sum(Q(3, 4) ** (bits(m) - 1) for m, z in [(7, 7), (11, 11)]),
    )
    reject(
        "disagreement is sign-squared error",
        sum(y == 1 for y in v) == sum((y + 1) ** 2 for y in v),
    )
    # At input 1111, for the three ordered edges 01,12,23, only 01 wins.
    chain = [(3, 3), (6, 6), (12, 12)]
    selected = [not any(m & r for r, v in chain[:i]) for i, (m, _) in enumerate(chain)]
    reject("replace earlier satisfied tests by earlier winners", selected == [True, False, True])
    # For the ordered edges 12, 01, 23 the last two winners are incompatible.
    # Both outer edges satisfied force the first edge to be satisfied.
    winners = [[(x & 3 == 3) and (x & 6 != 6), (x & 12 == 12) and (x & 6 != 6)] for x in range(16)]
    reject(
        "disjoint underlying terms imply independent tests",
        16 * sum(a * b for a, b in winners)
        == sum(a for a, b in winners) * sum(b for a, b in winners),
    )
    # Delta = x1 - x2, b_J = 1, outside cutoff zero. Only the first
    # term supplies the mask, so swapping the pair also moves the mask.
    def project_first(first, second):
        a, b = truth(2, [first]), truth(2, [second])
        delta = walsh([u - v for u, v in zip(a, b)])
        return [c if s & ~first[0] == 0 else 0 for s, c in enumerate(delta)]

    x1, x2 = (1, 1), (2, 2)
    before, after = project_first(x1, x2), project_first(x2, x1)
    check(before == [0, -2, 0, 0] and after == [0, 0, -2, 0], "surviving characters")
    reject("projection swap without symmetric mask", after == [-c for c in before])

    # g = 16 times the origin indicator on a 4+4 split. Keep both
    # slices in full. Flatness lets us take the 21st power exactly.
    spike = walsh([16] + [0] * 255)
    p = [Q(c, 256) ** 2 for c in spike]
    check(p == [Q(1, 256)] * 256, "point mass spectrum")
    a, ma, ea, *_ = spectrum_slice(spike, 255, 15, omit=False)
    b, mb, eb, *_ = spectrum_slice(spike, 255, 240, omit=False)
    check(len(a) == len(b) == 16 and ea == eb == 0 and ma == mb == 1, "full slice budgets")
    lhs = len(p) ** 21 * p[0] ** 20
    degree = sum((1 << bits(s)) * z for s, z in enumerate(p))
    without = lift_bound(ma, mb, 1)
    check(lhs == 256 and without == Q(1048576, 6561), "recovery witness")
    reject("omit degree during recovery", lhs <= without)
    check(degree == Q(3, 2) ** 8 and lhs <= lift_bound(ma, mb, degree), "restored degree")
    print("Recovery without degree factor %s > %s | restored with D0 = %s" % (lhs, without, degree))

    gain = sum(
        (x & 3 != 3) and ((x | (3 << (2 * j))) & 3 == 3) for j in range(2) for x in range(16)
    )
    reject("planting gain always at most half the cap", 2 * gain <= 16)
    check(len(set(rejected)) == 22, "negative control coverage")
    return len(rejected)


def main():
    print("AST " + audit())
    print("DNFs %d | restriction coefficients %d | entropy axes %d" % check_examples())
    print("Discounted matrices %d | hypercontractive fibers %d" % check_half_lift())
    print("Lift matrices %d | fibers %d | positive log %d | discarded rows %d" % lift_tests())
    print(
        "Components %d | survival integrals %d | useful decodings %d"
        % (component_checks(), record_checks(), useful_checks())
    )
    print("Expansions %d | nonzero component identities %d" % extra_local_tests())
    print("Compressed long-term cases %d | parameter checks %d" % (large_cases(), constants()))
    print("Signed core neighborhoods %d | literal laws %d" % test_cores())
    print("Star extensions %d | third moments %d | partitions %d" % star_tests())
    print("Parameter cases %d | overlap scales %d" % (parameters(), edge_tests()))
    print("Tribes spectra %d | transversal pairs %d" % (check_tribes(), spread_checks()))
    print("Fixed powers 1, 3/2, 19/10 | tail layers %d" % lower_layers())
    print("Planted masks %d | gate laws %d" % planted_tests())
    print("Affine families %d | term pairs %d" % affine_tests())
    print("Centered lists %d | resampling variances %d" % resampling_tests())
    print("Without replacement %d | central hits %d | change sums %d" % saturation_tests())
    print("Mixed law inputs %d | list-input pairs %d" % mixed_tests())
    print("Term pairs %d | swaps %d | nonzero tails %d" % pair_projection_tests())
    print("Finite differences %d" % finite_differences())
    print("Negative controls rejected %d" % controls())
    print("PASS")


if __name__ == "__main__":
    main()
