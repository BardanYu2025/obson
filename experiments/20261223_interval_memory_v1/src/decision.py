import json
from .toy import SEEDS, ARMS, STEPS, OUT, record


def decide():
    answer = {}
    for seed in SEEDS:
        rows = [json.loads((OUT / f"{arm}-{seed}.json").read_text()) for arm in ARMS]
        for key in ("stream", "initial"):
            assert len({r[key] for r in rows}) == 1
        assert all(r["metrics"]["0"] == rows[0]["metrics"]["0"] for r in rows)
        base, joint, wrong = [r["metrics"][str(STEPS)] for r in rows]
        eligible = (
            lambda a: a["length"] >= 0.9 and a["joint"] >= 0.5 and a["far"] >= 0.4
        )
        read = [
            joint["read"][j] <= 0.95 * min(base["read"][j], wrong["read"][j])
            for j in range(3)
        ]
        answer[str(seed)] = dict(
            eligible=eligible(base) and eligible(joint),
            protected=joint["joint"] >= base["joint"] - 0.02
            and joint["far"] >= base["far"] - 0.02
            and joint["recall"] >= base["recall"] - 0.02
            and joint["false"] <= base["false"] + 0.02,
            merge=joint["merged"] <= 0.95 * min(base["merged"], wrong["merged"]),
            read=read,
            vs_raw=[joint["read"][j] < base["raw"][j] for j in range(3)],
        )
    transfer = any(
        all(v["read"][i] and v["vs_raw"][i] for v in answer.values()) for i in range(3)
    )
    result = (
        all(v["eligible"] and v["protected"] and v["merge"] for v in answer.values())
        and transfer
    )
    record(
        "decision",
        dict(seeds=answer, shared_transfer=transfer, joint_gpu_candidate=result),
    )
    print(answer, result)


if __name__ == "__main__":
    decide()
