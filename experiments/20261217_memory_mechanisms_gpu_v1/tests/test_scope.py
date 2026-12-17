from copy import deepcopy
import pytest
from src import identity
from src.scope import mandate, validate_plan, validate_completed, result_scope


def actual():
    return identity.read(identity.ROOT / "configs/original-coverage.json")


def test_macro_only_is_not_a_rescue():
    support = actual()
    report = mandate(support)
    for v in (True, False):
        support["opposed"]["supplement"] = {"eligible": v, "effective": 100 if v else 0}
        assert mandate(support) == report
    assert not report["original_eligible"] and not report["promotion_allowed"]
    support["opposed"]["eligible"] = True
    with pytest.raises(ValueError, match="locked"):
        mandate(support)


@pytest.mark.parametrize("key", ["far", "profile", "opposed", "turn", "pairs"])
def test_missing_or_changed_addresses_block(key):
    support = actual()
    with pytest.raises(ValueError, match="missing"):
        mandate({k: v for k, v in support.items() if k != key})
    support[key]["questions"] -= 1
    with pytest.raises(ValueError, match="locked"):
        mandate(support)


def test_other_coverage_failure_is_fatal(monkeypatch):
    support = actual()
    monkeypatch.setitem(identity.CFG, "min_pair_products", 39)
    with pytest.raises(ValueError, match="pairs"):
        mandate(support)


def test_no_upgrade_in_replay_or_export():
    report = mandate(actual())
    plan = dict(support=actual(), mandate=report)
    decision = dict(**result_scope({"stable": True}), mandate=report)
    validate_completed(decision, plan)
    for key, value in [
        ("scope", "independent_review_only"),
        ("original_eligible", True),
        ("promotion_allowed", True),
        ("final_opened", True),
        ("protection", "passed"),
    ]:
        changed = deepcopy(decision)
        changed[key] = value
        with pytest.raises(ValueError):
            validate_completed(changed, plan)
    plan["mandate"] = dict(**report)
    plan["mandate"]["promotion_allowed"] = True
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_completion_cannot_relabel_thresholds():
    context = mandate(actual())
    plan = dict(support=actual(), mandate=context)
    record = dict(**result_scope({"stable": True}), mandate=context)
    with pytest.raises(ValueError):
        validate_completed(dict(record, passed=True), plan)
    with pytest.raises(ValueError):
        validate_completed(dict(record, conclusions={"far": "approved"}), plan)
    with pytest.raises(ValueError):
        validate_completed(
            dict(record, numerical_only=dict(passed=dict(stable=False))), plan
        )
