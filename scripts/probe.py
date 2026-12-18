"""Small task-design checks. Run with Python 3.10+ on the Mac or Colab."""
import hashlib
import itertools
import json
import random
from pathlib import Path


def satisfies(bits, formula):
    return all(any(bits[i] == sign for i, sign in clause) for clause in formula)


def sat_probe(rng, n=8, trials=100):
    assignments = list(itertools.product(range(2), repeat=n))
    clauses = [tuple(zip(indices, signs))
               for indices in itertools.combinations(range(n), 3)
               for signs in itertools.product(range(2), repeat=3)]
    rows = []
    for m in (24, 32, 40):
        counts = []
        for _ in range(trials):
            formula = rng.sample(clauses, m)
            counts.append(sum(satisfies(x, formula) for x in assignments))
        rows.append(dict(n=n, clauses=m, total=trials, unsat=counts.count(0),
                         unique=counts.count(1), multiple=sum(k > 1 for k in counts)))
    return rows


def track(ops):
    state = 0
    for op in ops:
        state = op[state]
    return state


def order_probe(rng, trials=100):
    perms = list(itertools.permutations(range(5)))
    changed = 0
    for _ in range(trials):
        ops = rng.choices(perms, k=8)
        shuffled = rng.sample(ops, len(ops))
        changed += track(ops) != track(shuffled)
    return dict(pairs=trials, different_target=changed)


def main():
    seed = 21
    result = dict(seed=seed, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sat=sat_probe(random.Random(seed)), order=order_probe(random.Random(seed)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
