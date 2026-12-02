"""Reproduce selection boundaries, graduate the GPU microbatch only on matched evidence."""

import copy
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import comparison, selection, throughput
from src.calendar_rules import split_codes
from src.common import HORIZONS, ROOT, read_json
from src.dataset import CUTOFF
from src.objective import optimizer, update
from src.views import blank_stats, sample
from test_audit import synthetic_corpus
from test_batch import small


def test_precise_calendar_cuts_and_holdout_products():
    dates = np.array(
        [
            "2022-09-30T23:59",
            "2022-10-01",
            "2022-12-31T23:59",
            "2023-01-01",
            "2026-09-12T03:00",
            "2026-09-12T03:01",
        ],
        dtype="datetime64[m]",
    ).astype(int)
    for held in (False, True):
        np.testing.assert_array_equal(
            split_codes(dates, held, CUTOFF), np.asarray([0, 1, 1, 2, 2, 3]) + 4 * held
        )


def test_joint_whole_blocks_exclude_partial_edges_and_missing_horizon():
    begin = (date(2023, 1, 2) - selection.WEEK_ZERO).days // 7
    weeks = np.arange(begin - 1, begin + 4)
    support = np.ones((len(weeks), len(comparison.COMPONENTS) + 18), bool)
    support[2, -1] = False
    result = selection.blocks(
        weeks,
        support,
        1,
        {
            "development_start": "2023-01-01",
            "development_last_inclusive": "2023-01-25T03:00",
        },
    )
    assert result["occupied"] == 5 and result["complete"] == 3
    assert result["complete_with_all_components"] == 2
    assert result["by_metric"]["R"]["complete"] == 3
    assert result["by_metric"]["U_delta_oi"]["complete"] == 2


def test_locked_manifest_can_decide_using_the_actual_ragged_support():
    design = selection.load_design()
    assert design["qualified"] and [
        t["complete_with_all_components"] for t in design["scales"]
    ] == [20, 10]
    data = np.array(design["cases"])
    assert len(data) == 512 and set(data[data[:, 0] == 2, 1]) == set(HORIZONS)
    # Generate paired losses with known effects; these are hypothetical, never observed model scores.
    rng = np.random.default_rng(7741)
    shape = (len(data), len(design["component_columns"]))
    bits = np.unpackbits(
        np.frombuffer(bytes.fromhex(design["truth_support_packed_hex"]), dtype=np.uint8)
    )
    mask = bits[: np.prod(shape)].reshape(shape).astype(bool)
    assert selection.support_id(mask) == design["truth_support_sha256"]
    a = np.where(mask, rng.uniform(0.5, 2, shape), np.nan)
    rules = read_json(ROOT / "configs/protocol.json")["comparison"]

    def score(other):
        return [
            comparison.paired_statistics(
                a, other, data[:, -1], table["weeks"], rules["development_blocks"]
            )
            for table in design["scales"]
        ]

    favorable = score(a * (0.86 + rng.normal(0, 0.004, a.shape)))
    failed = {"42": [], "43": []}

    def result(second):
        return comparison.interpret({"42": favorable, "43": second}, failed, rules)

    assert result(favorable)["selected_for_next_stage"] == "P3"
    undercovered = comparison.interpret(
        {"42": favorable, "43": favorable}, failed, rules, qualified_design=False
    )
    assert undercovered["selected_for_next_stage"] is None
    assert (
        "prescore_whole_block_support_below_minimum" in undercovered["decision_reasons"]
    )
    tied = score(a)
    assert (
        comparison.interpret({"42": tied, "43": tied}, failed, rules)["decision"]
        == "retain_reference_P2"
    )
    assert result(tied)["selected_for_next_stage"] == "P2"
    guard = copy.deepcopy(favorable)
    guard[0]["metrics"]["U"]["change"] = 0.15
    assert result(guard)["selected_for_next_stage"] == "P2"
    broken = comparison.interpret(
        {"42": favorable, "43": favorable}, {"42": ["R"], "43": []}, rules
    )
    assert broken["selected_for_next_stage"] is None


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_mixed_microbatch_preserves_exposures_loss_gradient_and_update(tmp_path, arm):
    corpus = synthetic_corpus(tmp_path)
    stats = blank_stats()
    serial = small(arm, stats)
    batched = copy.deepcopy(serial)
    one = update(
        serial, optimizer(serial), corpus, stats, 42, 1, 1000, (6, 3, 3), microbatch=1
    )
    many = update(
        batched, optimizer(batched), corpus, stats, 42, 1, 1000, (6, 3, 3), microbatch=4
    )
    assert (
        one["exposure"] == many["exposure"]
        and one["description_counts"] == many["description_counts"]
    )
    for key in ("loss", "grad_norms_E_D_A", "description_loss_by_horizon"):
        np.testing.assert_allclose(one[key], many[key], rtol=1e-4, atol=2e-6)
    for key in ("field_hits", "blocks_queries_expanded", "past_field_miss_probability"):
        np.testing.assert_array_equal(one[key], many[key])
    for p, q in zip(serial.parameters(), batched.parameters()):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=3e-6)
            torch.testing.assert_close(p, q, rtol=2e-4, atol=3e-6)


def test_ragged_decoding_keeps_distinct_query_and_neighbor_addresses(tmp_path):
    corpus = synthetic_corpus(tmp_path)
    stats = blank_stats()
    model = small("P3", stats)
    samples = [sample(corpus.shard(0), i, stats) for i in (160, 320, 280)]
    z = model.encode(samples)
    req = [[1, 3, 3], [2, 8, 10, 9, 7], []]
    tables = [
        (s.query, s.period, s.current, s.block, s.slot, r) for s, r in zip(samples, req)
    ]
    reads = model.read_ragged(z, tables)
    for i, (row, table) in enumerate(zip(reads, tables)):
        one = model.read(z[i : i + 1], *table)
        assert row[2] == one[2]
        for got, want in zip(row[:2], one[:2]):
            torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-5)


def test_gpu_size_choice_requires_both_arms_time_and_memory(monkeypatch):
    cfg = {
        "candidates": [1, 4, 8, 16],
        "timed_updates": 2,
        "memory_fraction": 0.8,
        "near_fastest_ratio": 1.03,
    }
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100, 100))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        throughput, "memory_sample", lambda *a: SimpleNamespace(x=range(512))
    )

    def fake(arm, size, *rest):
        if arm == "P3" and size == 8:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return {
            "median_update_seconds": {1: 4, 4: 2, 8: 1}[size],
            "max_shape_peak_reserved_bytes": 2 * size,
        }

    monkeypatch.setattr(throughput, "trial", fake)
    result = throughput.benchmark(None, None, None, None, cfg)
    assert result["chosen"] == 4 and len(result["trials"]) == 3
    assert result["trials"][-1]["reason"] == "cuda_oom"
    result["trials"][0]["arms"]["P2"]["median_update_seconds"] = 0.07
    assert throughput.choose(result["trials"], 1.03) == 1
    for invalid in (float("nan"), 0, float("inf")):
        result["trials"][0]["arms"]["P2"]["median_update_seconds"] = invalid
        assert throughput.choose(result["trials"], 1.03) == 4


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_full_width_full_window_mixed_batch(arm, tmp_path):
    from src.model import StateModel
    from src.objective import batch_losses, example_loss
    from src.views import spans_for_mask

    corpus = synthetic_corpus(tmp_path, 17)
    sh = corpus.shard(0)
    stats = blank_stats()
    end = len(sh.time) - 15
    samples = [
        sample(sh, end, stats),
        sample(sh, end, stats, spans_for_mask(sh, end, np.random.default_rng(43))),
        sample(sh, end, stats),
    ]
    assert all(len(s.x) == 512 for s in samples)
    torch.manual_seed(608)
    model = StateModel(arm, stats)
    tasks, horizons, weights = [0, 1, 2], [0, 0, 1], [1, 0.25, 0.1]
    reference = []
    for i in tasks:
        loss, _ = example_loss(
            model, samples[i], i, np.random.default_rng(920 + i), horizons[i]
        )
        (loss * weights[i]).backward()
        reference.append(loss.detach())
    gradients = [
        p.grad.clone() if p.grad is not None else None for p in model.parameters()
    ]
    model.zero_grad(set_to_none=True)
    result = batch_losses(
        model, samples, tasks, [np.random.default_rng(920 + i) for i in tasks], horizons
    )
    values = torch.stack([v for v, _ in result])
    torch.testing.assert_close(values, torch.stack(reference), rtol=2e-5, atol=2e-6)
    (values * values.new_tensor(weights)).sum().backward()
    for p, want in zip(model.parameters(), gradients):
        if want is None:
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, want, rtol=4e-4, atol=5e-6)
