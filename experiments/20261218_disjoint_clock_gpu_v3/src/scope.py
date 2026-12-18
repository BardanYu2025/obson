"""Keep the prior scientific gate separate from permission to run the mechanism study."""

from . import identity

TASKS = ("far", "profile", "opposed", "turn", "pairs")
BALANCED = TASKS[:3]


def original(support):
    if set(support) != set(TASKS):
        raise ValueError("missing or unexpected evaluation")
    raw = {}
    for key in TASKS:
        row = support[key]
        raw[key] = {k: v for k, v in row.items() if k != "supplement"}
    return raw


def mandate(support):
    """Only the previously observed raw-count shortfall is in scope. No run-time override."""
    raw = original(support)
    prior = identity.read(identity.ROOT / "configs/original-coverage.json")
    if raw != prior:
        raise ValueError("Coverage differs from the locked first preflight")
    cfg = identity.CFG
    failed = []
    for key, r in raw.items():
        pair = key == "pairs"
        minimum = cfg["min_pair_products"] if pair else cfg["min_products"]
        if (
            r["blocks"] < cfg["min_blocks"]
            or r["products"] < minimum
            or r["questions"] < 1
            or r["parents"] < 1
            or (pair and r["parents"] < cfg["min_pairs"])
            or (key in BALANCED and r["balanced_products"] < minimum)
        ):
            raise ValueError("Unapproved coverage failure: " + key)
        if r["effective"] < cfg["min_effective"]:
            failed.append(key)
        if r["eligible"] != (r["effective"] >= cfg["min_effective"]):
            raise ValueError("Inconsistent original eligibility")
    if failed != ["opposed"]:
        raise ValueError("Expected the single locked shortfall")
    return dict(
        scope="mechanism_only",
        promotion_allowed=False,
        final_opened=False,
        original_eligible=False,
        unresolved=["opposed"],
        protection="unresolved_original_coverage",
        original_min_effective=cfg["min_effective"],
        opposed_effective=raw["opposed"]["effective"],
        supplementary_used_for_admission=False,
    )


def validate_plan(plan):
    expected = mandate(plan["support"])
    if plan["mandate"] != expected:
        raise ValueError("Mechanism mandate mismatch")
    if plan["new_support"] != identity.read(identity.ROOT / "configs/extra.json"):
        raise ValueError("changed local/distractor eligibility")
    if plan["protocol"] != identity.CFG:
        raise ValueError("protocol")
    return expected


def validate_completed(record, plan):
    target = validate_plan(plan)
    for key, value in target.items():
        if record.get(key) != value:
            raise ValueError("incorrect mechanism mandate " + key)
    if record.get("mandate") != target or not record.get("conclusions"):
        raise ValueError("invalid mechanism result")
