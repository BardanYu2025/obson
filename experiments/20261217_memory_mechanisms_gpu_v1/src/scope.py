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
    return expected


def result_scope(contrasts):
    # Even simultaneous success on every numerical test cannot qualify a model.
    return dict(
        scope="mechanism_only",
        promotion_allowed=False,
        original_eligible=False,
        final_opened=False,
        protection="unresolved_original_coverage",
        conclusions=dict(
            opposed="insufficient_raw_calendar_coverage",
            far="estimate_only_protection_unresolved",
            profile="estimate_only_protection_unresolved",
            stable="met_exploratory_criterion"
            if contrasts["stable"]
            else "exploratory_criterion_not_met",
        ),
    )


def validate_completed(record, plan):
    scope = validate_plan(plan)
    for key in (
        "scope",
        "promotion_allowed",
        "original_eligible",
        "final_opened",
        "protection",
    ):
        if record.get(key) != scope[key]:
            raise ValueError("Invalid completion scope: " + key)
    if record.get("mandate") != scope:
        raise ValueError("Invalid completion mandate")

    if "passed" in record or "relative_evidence" in record:
        raise ValueError("Numerical flags cannot be top-level acceptance")
    allowed = [result_scope({"stable": v})["conclusions"] for v in (True, False)]
    if record.get("conclusions") not in allowed:
        raise ValueError("Invalid mechanism conclusions")
    if (
        "numerical_only" in record
        and record["conclusions"]
        != result_scope(record["numerical_only"]["passed"])["conclusions"]
    ):
        raise ValueError("Exploration conclusion mismatch")
