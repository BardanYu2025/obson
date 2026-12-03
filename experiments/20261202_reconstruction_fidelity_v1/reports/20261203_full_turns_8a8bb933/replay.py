"""Reproduce the final minute-turn and five-minute OHLC audit using exported numbers."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
from src.views import sample, U
from src.reconciliation import physical_bars

RUNS = ["P2-42", "P2-43", "P3-42", "P3-43"]
STAGES = ["before_correction", "deployed"]
FIELDS = ["open", "high", "low", "close"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def move_masks(direction):
    last = np.r_[0, direction[:-1]]
    return last * direction < 0, last * direction > 0


def turn_match(direction, predicted, times):
    """One-to-one same peak/trough orientation, shifted by at most one minute in one session."""
    turns, _ = move_masks(direction)
    guesses, _ = move_masks(predicted)
    sessions = np.cumsum(np.r_[False, np.diff(times) != 1])[1:]
    hits = 0
    for group in np.unique(sessions):
        for side in (-1, 1):
            targets = np.flatnonzero(turns & (direction == side) & (sessions == group))
            candidates = np.flatnonzero(guesses & (predicted == side) & (sessions == group))
            j = 0
            for i in targets:
                while j < len(candidates) and candidates[j] < i - 1:
                    j += 1
                if j < len(candidates) and candidates[j] <= i + 1:
                    hits += 1
                    j += 1
    return hits


def add_moves(counts, prices, actual, times, tick, protected):
    delta = np.diff(actual)
    adj = np.diff(times) == 1
    t = np.rint(delta / tick).astype(int)
    np.testing.assert_allclose(t * tick, delta, atol=1e-7, rtol=0)
    direction = np.sign(t) * adj
    guessed_delta = np.diff(prices)
    pred = np.sign(guessed_delta) * adj
    turn, same = move_masks(direction)
    pred_turn, _ = move_masks(pred)
    right = direction == pred
    both_legs = turn & pred_turn & right
    masks = {"all": adj, "reversal": turn, "continuation": same, "after_break_or_flat": adj & ~(turn|same),
             "one_quote_step": adj & (np.abs(t) == 1), "multiple_quote_steps": adj & (np.abs(t) >= 2),
             "projection_invariant": adj & protected, "projection_can_change": adj & ~protected}
    abs_steps = np.abs(t)
    previous_steps = np.r_[0,abs_steps[:-1]]
    protected_both = protected & np.r_[False,protected[:-1]]
    for label, mask in (("both_legs_invariant", protected_both),
                        ("at_least_one_leg_can_change", ~protected_both),
                        ("both_legs_ge_two_quote_steps", (abs_steps >= 2) & (previous_steps >= 2)),
                        ("at_least_one_leg_one_quote_step", (abs_steps == 1) | (previous_steps == 1))):
        counts["turns_" + label] += int((turn & mask).sum())
        counts["turn_hits_" + label] += int((both_legs & mask).sum())
    for name, condition in (("one_quote_step", abs_steps==1), ("multiple_quote_steps", abs_steps>=2)):
        masks["reversal_" + name] = turn & condition
        masks["continuation_" + name] = same & condition
    for label, mask in masks.items():
        for side, name in [(-1,"down"), (1,"up")]:
            selected = mask & (direction == side)
            counts[f"{label}_{name}_total"] += int(selected.sum())
            counts[f"{label}_{name}_hits"] += int((selected & right).sum())
            counts[f"{label}_{name}_hits_ge_half_step"] += int((selected & right & (np.abs(guessed_delta) >= tick/2)).sum())
    for side, name in [(-1,"peak"), (1,"trough")]:
        true_turn = turn & (direction == side)
        counts[name + "_total"] += int(true_turn.sum())
        counts[name + "_both_legs_hits"] += int((true_turn & both_legs).sum())
    counts["predicted_turns"] += int(pred_turn.sum())
    counts["true_turns"] += int(turn.sum())
    counts["exact_turn_hits"] += int(both_legs.sum())
    counts["one_minute_tolerant_turn_hits"] += turn_match(direction, pred, times)
    flat = (delta == 0) & adj
    counts["flat_total"] += int(flat.sum())
    counts["flat_false_move_any"] += int((flat & (pred != 0)).sum())
    counts["flat_false_move_ge_half_step"] += int((flat & (np.abs(guessed_delta) >= tick/2)).sum())


def five_groups(s, ix):
    geo = s.geom
    parents = np.flatnonzero((s.period == 1) & np.isfinite(s.target[:,0]) & (geo[:,4] == 1)
                             & np.isfinite(s.physical[:,:4]).all(1) & ((geo[:,1] - geo[:,0]) == 5)
                             & ((geo[:,3] - geo[:,2]) == 5))
    intervals = []
    for p in parents:
        children = ix[(geo[ix,0] >= geo[p,0]) & (geo[ix,1] <= geo[p,1])]
        if len(children) != 5:
            continue
        assert geo[children[0],0] == geo[p,0] and geo[children[-1],1] == geo[p,1]
        assert geo[children[0],2] == geo[p,2] and geo[children[-1],3] == geo[p,3]
        np.testing.assert_array_equal(geo[children[1:],2],geo[children[:-1],3])
        np.testing.assert_array_equal(aggregate(s.physical[children,:4]), s.physical[p,:4])
        intervals.append((p, children))
    return intervals


def aggregate(px):
    return np.array([px[0,0], px[:,1].max(), px[:,2].min(), px[-1,3]])


def check_window(pred, raw, anchor, times, recorded):
    actual = raw[:,3]
    close = pred[:,3]
    adj = np.diff(times) == 1
    diff = np.diff(actual)
    step = np.diff(close)
    values = {"model_error": np.abs(pred / raw - 1).mean(0), "flat_error": np.abs(anchor / raw - 1).mean(0),
              "span": np.ptp(close) / np.ptp(actual), "correlation": np.corrcoef(actual,close)[0,1],
              "up": (adj & (diff > 0)).sum(), "down": (adj & (diff < 0)).sum(),
              "up_hits": (adj & (diff > 0) & (step > 0)).sum(), "down_hits": (adj & (diff < 0) & (step < 0)).sum()}
    for key, value in values.items():
        np.testing.assert_allclose(value, recorded[key], rtol=1e-11, atol=1e-12)


def cross_summary(points):
    # Each row: raw OHLC, direct OHLC, aggregated OHLC, local tick.
    real, direct, minute = (np.array([r[i] for r in points]) for i in range(3))
    tick = np.array([r[3] for r in points])[:, None]
    output = {"count":len(points)}
    for key, a, b in [("direct_vs_truth", direct, real), ("aggregated_vs_truth", minute, real),
                      ("direct_vs_aggregated", direct, minute)]:
        gap = np.abs(a-b)
        ticks = gap/tick
        output[key] = {"mean_native": gap.mean(axis=0).tolist(), "mean_tick":ticks.mean(axis=0).tolist(),
                       "median_tick":np.median(ticks,axis=0).tolist(), "p90_tick":np.quantile(ticks,.9,axis=0).tolist(),
                       "mean_bp_of_true_field":(1e4*gap/real).mean(axis=0).tolist(),
                       "at_least_one_tick":(ticks>=1).sum(axis=0).tolist()}
    return output


def main(cache, archive, review, metadata):
    cfg = EXP / "configs"
    panel = json.loads((cfg/"validation.json").read_text())["cases"]
    symbols = json.loads(gzip.decompress((cfg/"snapshot.json.gz").read_bytes()))["files"]
    fits = json.loads((cfg/"fit_scales.json").read_text())
    assert digest(cache/"catalogue.json")==fits["catalogue"]
    catalogue=json.loads((cache/"catalogue.json").read_text())["files"]
    stats = {k:np.asarray(v) for k,v in fits["scales"].items()}
    with metadata.open(encoding="utf-8-sig") as f:
        instruments = {r["instrument_id"]:float(r["price_tick"]) for r in csv.DictReader(f) if r["ins_class"]=="FUTURE" and r["price_tick"]}
    ticks = {}
    @lru_cache(maxsize=128)
    def shard(sid):
        def load(name):
            key = f"s{sid:04d}/{name}.npy"
            assert digest(cache/key)==catalogue[key]
            return np.load(cache/key,mmap_mode="r",allow_pickle=False)
        return SimpleNamespace(time=load("time"),flags=load("flags"),segment=load("segment"),
                               bars=[load(k) for k in (1,5,15,60)])
    def price_step(sid):
        if sid not in ticks:
            spec = symbols[sid]
            value = instruments.get(spec["symbol"], instruments.get(spec["contract"]))
            assert value is not None and value > 0
            bars = shard(sid).bars[0]["v"][:,:4]
            good=np.isfinite(bars).all(1)
            lattice = bars[good]/value
            np.testing.assert_allclose(lattice, np.rint(lattice), atol=1e-6, rtol=0)
            close = bars[:,3]
            consecutive = np.diff(shard(sid).time)==1
            assert np.any(consecutive & np.isclose(np.abs(np.diff(close)),value,rtol=0,atol=1e-7))
            ticks[sid]=value
        return ticks[sid]
    archive_sha = digest(archive)
    assert archive_sha=="8a8bb9336698cea232aead7d704cf655be905515db83f05b3542de39385bfba1"
    assert digest(review)=="607e010f0cef6c4486299e9274e20730a16054b4cf953dc4efc084be94a08b9f"
    with tarfile.open(review) as t:
        prior = {r:json.load(t.extractfile(f"runs/path64-{r}/monitor-5000/windows.json")) for r in RUNS}
    official = json.loads((EXP/"reports/20261203_validation_607e010f/evidence.json").read_text())
    prev_four=json.loads((EXP/"reports/20261203_fixed_turns/evidence.json").read_text())["runs"]
    with tarfile.open(archive) as t:
        all_members = t.getmembers()
        assert len({m.name for m in all_members}) == len(all_members) and all(m.isdir() or m.isfile() for m in all_members)
        files={m.name:t.extractfile(m).read() for m in all_members if m.isfile()}
    expected={f"runs/path64-{r}/monitor-5000/queries/{i:04d}-{c['source']}-{c['row']}.npz"
               for i,c in enumerate(panel) for r in RUNS}
    assert expected==set(files)
    totals={r:{stage: Counter() for stage in STAGES} for r in RUNS}
    cross={r:defaultdict(list) for r in RUNS}
    weeks={r:defaultdict(Counter) for r in RUNS}
    four={r:Counter() for r in RUNS}
    changes={r:Counter() for r in RUNS}
    first={}
    for i, c in enumerate(panel):
        sid, row=c["source"],c["row"]
        sh=shard(sid)
        assert sh.time[row]==c["minute_start_shanghai"]
        s=sample(sh,row,stats)
        ix=np.flatnonzero((s.period==0)&(s.age>=1)&(s.age<=64)&np.isfinite(s.target[:,0])&np.isfinite(s.physical[:,:4]).all(1))
        assert len(ix)==c["true_eligible_slots"]
        if len(ix)==64:
            np.testing.assert_array_equal(s.age[ix],np.arange(64,0,-1))
            tick=price_step(sid)
            times=s.geom[ix,3]
            truth=s.physical[ix,:4]
            partitions=five_groups(s,ix)
            # The structural labels are the P3 fixed projection's abilities on this same input in both arms.
            signatures=[(int(g),*U[j]) if g>=0 and s.facts[g,4] else None for g,j in zip(s.block[ix],s.slot[ix])]
            invariant=np.array([a==b for a,b in zip(signatures,signatures[1:])])
        for run in RUNS:
            key=f"runs/path64-{run}/monitor-5000/queries/{i:04d}-{sid}-{row}.npz"
            with np.load(io.BytesIO(files.pop(key)),allow_pickle=False) as z:
                for name, original in (("period",s.period),("age",s.age),("geom",s.geom),("physical",s.physical),
                                       ("anchor",s.anchor),("truth",s.target),("current",s.current),("slot",s.slot),("block",s.block)):
                    np.testing.assert_allclose(z[name],original,rtol=1e-12,atol=1e-12,equal_nan=True)
                if run.startswith("P3"):
                    np.testing.assert_allclose(z["state"][:160],s.facts.flatten(),rtol=1e-6,atol=1e-7)
                if len(ix)!=64:
                    assert prior[run][i]=={"eligible_slots":len(ix)}
                    continue
                price_by_stage={}
                for stage in STAGES:
                    full=physical_bars(z[stage],s.anchor)[:,:4]
                    pred=full[ix]
                    check_window(pred,truth,s.anchor,times,prior[run][i][stage])
                    counts=Counter()
                    add_moves(counts,pred[:,3],truth[:,3],times,tick,invariant)
                    totals[run][stage].update(counts)
                    price_by_stage[stage]=pred[:,3]
                    if stage=="deployed":
                        weeks[run][str(c["market_week"])].update(counts)
                        if i<4:
                            four[run].update(counts)
                        for p,children in partitions:
                            measured=s.physical[p,:4]
                            direct=full[p]
                            child=aggregate(full[children])
                            assert np.isfinite([direct,child]).all()
                            cross[run][symbols[sid]["contract"]].append((measured,direct,child,tick))
                            if run not in first:
                                start=int(sh.time[row]+s.geom[p,2]+1)
                                first[run]={"contract":symbols[sid]["contract"],"local_start":str(np.datetime64(start,"m")),
                                            "truth":measured.tolist(),"direct":direct.tolist(),"from_minute":child.tolist(),"tick":tick}
                adj=np.diff(times)==1
                actual=np.sign(np.diff(truth[:,3]))
                pre=np.sign(np.diff(price_by_stage["before_correction"]))
                post=np.sign(np.diff(price_by_stage["deployed"]))
                for label, mask in (("invariant",invariant),("can_change",~invariant)):
                    scored=mask & adj & (actual!=0)
                    changes[run][label+"_n"]+=int(scored.sum())
                    changes[run][label+"_fixed"]+=int((scored & (pre!=actual) & (post==actual)).sum())
                    changes[run][label+"_spoiled"]+=int((scored & (pre==actual) & (post!=actual)).sum())
    result={}
    for run in RUNS:
        c=totals[run]["deployed"]
        assert c["true_turns"]==2712 and c["all_up_total"]==3024 and c["all_down_total"]==3052 and c["flat_total"]==1349
        assert sum(len(rows) for rows in cross[run].values())==1428
        assert changes[run]["invariant_fixed"]==changes[run]["invariant_spoiled"]==0
        bounds=prev_four[run]["total"]["both_legs_of_turn"]
        assert bounds["min_hits"]<=four[run]["exact_turn_hits"]<=bounds["max_hits"]
        expected_recall=official["runs"]["path64-"+run]["5000"]["balanced_recall"]
        np.testing.assert_allclose((c["all_down_hits"]/3052+c["all_up_hits"]/3024)/2,expected_recall,rtol=1e-12)
        parents=cross_summary(sum(cross[run].values(),[]))
        for comparison in ("direct_vs_truth","aggregated_vs_truth","direct_vs_aggregated"):
            # Native quotation units cannot be pooled across contracts.
            parents[comparison].pop("mean_native")
        result[run]={"minutes":totals[run],"weeks_deployed":weeks[run],"four_example_exact_turns":four[run]["exact_turn_hits"],
                     "projection_changes":changes[run],"five_minute_pooled":parents,
                     "five_minute_by_contract":{k:cross_summary(v) for k,v in sorted(cross[run].items())},
                     "first_five_minute":first[run]}
    return {"source_sha256":archive_sha,"matched_review_sha256":digest(review),"tick_metadata_sha256":digest(metadata),
            "query_file_count":len(expected),"panel":len(panel),"complete":119,"market_weeks":len(weeks[RUNS[0]]),
            "ohlc_order":FIELDS,"contract_grid_checked":{symbols[s]["contract"]:ticks[s] for s in sorted(ticks)},
            "per_run":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("cache","archive","review","metadata"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(main(**vars(args)),ensure_ascii=False,indent=2,allow_nan=False))
