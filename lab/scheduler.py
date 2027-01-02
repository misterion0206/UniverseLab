"""Only trusted scheduling code chooses candidates, pair membership and plan."""
import json
import secrets

from . import plans, worlds


def validate(proposal):
    """Return the family and its law parameters. Without a family it is the original 2D grid."""
    if type(proposal) is not dict:
        raise ValueError("Only a rule and its family may be proposed")
    data = dict(proposal)
    family = data.pop("family", worlds.GRID)
    if type(family) is not str or family not in worlds.PROPOSABLE:
        raise ValueError("Unknown rule family")
    fields, build = worlds.PROPOSABLE[family]
    if set(data) != set(fields):
        raise ValueError("Only a rule and its family may be proposed")
    if any(type(value) not in (str, int) or len(str(value)) > 128 for value in data.values()):
        raise ValueError("Invalid rule data")
    # Validate syntax before drawing the actual seed.
    try:
        build(data, 1, 1)
    except ValueError as error:
        raise ValueError(f'Invalid rule: {error}') from error
    return family, tuple(data[name] for name in fields)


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
        fields, build = worlds.PROPOSABLE[laws[0][0]]
        # A pair shares its start and, where the family has one, its network draw.
        seed, network = (1 + secrets.randbelow(2**32 - 1) for _ in range(2))
        return tuple(plans._insert(db, key, build(dict(zip(fields, law)), seed, network), plan, 0)
                     for key, (_, law) in zip(keys, laws))
