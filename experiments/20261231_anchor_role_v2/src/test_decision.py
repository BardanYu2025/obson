import pytest
import json
import decision as source
from base import save, sha


def panel(tmp_path, monkeypatch, field=None):
    monkeypatch.setattr(source, "ROOT", tmp_path)
    c = tmp_path / "configs"
    c.mkdir()
    save(c / "parents.json", {str(seed): dict(checkpoint="p") for seed in (873, 874)})
    save(tmp_path / "release.json", dict(files={}))
    save(
        tmp_path / "market.json",
        dict(
            release="earlier",
            panels={
                "a": {
                    "all": dict(
                        count=212,
                        effective=18.0,
                        interval=[[0.1]],
                        difference=[0.2] * 4,
                    )
                }
            },
        ),
    )
    rows = {}
    for seed in [873, 874]:
        for arm in "PUET":
            vector = [[0.8, 0.8, 0.3, 0.3]] * 2048
            seq = dict(mse=0.4, errors=[0.4] * 2048)
            sc = dict(
                precision=[0, 0, 0],
                paired=dict(change_count=1000, err=0.01, needed=0.2, hold=0.001),
                use=dict(model=vector[0]),
                per_use={
                    k: vector
                    for k in ("model", "address", "decoder", "uniform", "oracle")
                },
                model=seq,
                address=seq,
                decoder=seq,
                uniform=seq,
            )
            entry = dict(
                parameters=[11, 55],
                identity="data",
                init="same",
                scores=sc,
                parent="p",
                seed=seed,
                arm=arm,
                release="earlier",
                curve={
                    str(i): dict(precision=[0, 0, 0])
                    for i in (0, 128, 512, 1024, 1536, 2048)
                },
            )
            if field and arm == "E":
                entry[field] = [11, 54] if field == "parameters" else "changed"
            name = f"{seed}-{arm}.json"
            save(tmp_path / name, entry)
            rows[name] = sha(tmp_path / name)
    rows["market.json"] = sha(tmp_path / "market.json")
    save(c / "inputs.json", dict(files=rows, release="earlier"))


def test_roundtrip(tmp_path, monkeypatch):
    panel(tmp_path, monkeypatch)
    result = source.decide(tmp_path)
    assert (
        not result["candidate"]
        and json.loads(json.dumps(result, allow_nan=False))["decisions"]["873"]["keep"]
    )
    with (tmp_path / "873-P.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="result digest"):
        source.decide(tmp_path)


@pytest.mark.parametrize("field", ["parameters", "identity", "init"])
def test_change_rejected(tmp_path, monkeypatch, field):
    panel(tmp_path, monkeypatch, field)
    with pytest.raises(ValueError, match=field):
        source.decide(tmp_path)
