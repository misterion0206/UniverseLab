"""Only trusted scheduling code chooses candidates, pair membership and plan."""
import json
import secrets

from . import plans, worlds


def validate(proposal):
    """Return the family and rule. A proposal without a family is the original 2D grid."""
    if type(proposal) is not dict or set(proposal) not in ({"rule"}, {"family", "rule"}):
        raise ValueError("Only a rule and its family may be proposed")
    family, rule = proposal.get("family", worlds.GRID), proposal["rule"]
    if type(family) is not str or family not in worlds.PROPOSABLE:
        raise ValueError("Unknown rule family")
    if type(rule) is not str or len(rule) > 128:
        raise ValueError("Invalid rule data")
    # Validate syntax before drawing the actual seed.
    try:
        worlds.PROPOSABLE[family](rule, 1)
    except ValueError as error:
        raise ValueError(f'Invalid rule: {error}') from error
    return family, rule


def schedule(db, keys, plan):
    """Freeze a single job or two new paired jobs atomically. Never resume by reseeding."""
    keys = tuple(keys)
    if len(keys) not in (1, 2) or len(set(keys)) != len(keys):
        raise ValueError("Expected one candidate or a distinct pair")
    if type(plan) is not plans.ObservationPlan or plan.phase == "legacy":
        raise ValueError("New schedules require a new plan")
    if db.in_transaction:
        raise ValueError("Expected committed decisions")
    with db:
        db.execute("BEGIN IMMEDIATE")
        laws = []
        for key in keys:
            row = db.execute("""SELECT proposal,action,observation FROM dispositions
                                WHERE id=?""", (key,)).fetchone()
            if not row or row[1] not in ("select", "audit") or row[2] is not None:
                raise ValueError("Candidate is not open for scheduling")
            if db.execute("SELECT 1 FROM observations WHERE job=?", (key,)).fetchone():
                raise ValueError("World already frozen")
            laws.append(validate(json.loads(row[0])))
        if len(set(laws)) != len(laws):
            raise ValueError("Paired laws must differ")
        # A shared seed means a shared start only within one family.
        if len({family for family, _ in laws}) != 1:
            raise ValueError("Paired laws must share a family")
        seed = 1 + secrets.randbelow(2**32 - 1)
        return tuple(plans._insert(db, key, worlds.PROPOSABLE[family](rule, seed), plan, 0)
                     for key, (family, rule) in zip(keys, laws))
