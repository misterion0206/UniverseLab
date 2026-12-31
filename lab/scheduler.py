"""Only trusted scheduling code chooses candidates, pair membership and plan."""
import json
import secrets

from . import plans
from .world_spec import WorldSpec


def validate(proposal):
    if type(proposal) is not dict or set(proposal) != {"rule"}:
        raise ValueError("Only a rule may be proposed")
    rule = proposal["rule"]
    if type(rule) is not str or len(rule) > 20:
        raise ValueError("Invalid rule data")
    # Validate syntax before drawing the actual seed.
    try:
        WorldSpec(rule, 1)
    except ValueError as error:
        raise ValueError(f'Invalid rule: {error}') from error
    return rule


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
        rules = []
        for key in keys:
            row = db.execute("""SELECT proposal,action,observation FROM dispositions
                                WHERE id=?""", (key,)).fetchone()
            if not row or row[1] not in ("select", "audit") or row[2] is not None:
                raise ValueError("Candidate is not open for scheduling")
            if db.execute("SELECT 1 FROM observations WHERE job=?", (key,)).fetchone():
                raise ValueError("World already frozen")
            rules.append(validate(json.loads(row[0])))
        if len(set(rules)) != len(rules):
            raise ValueError("Paired laws must differ")
        seed = 1 + secrets.randbelow(2**32 - 1)
        return tuple(plans._insert(db, key, WorldSpec(rule, seed), plan, 0)
                     for key, rule in zip(keys, rules))
