"""Causal storage interventions. Storage bytes alone enter the decoder."""
import torch
from model import target
from testbed import counts, totals, paths
from functions import generated, rng


def emit(z, method):
    v = z.double()
    if method == 'single':
        data = z.float()
    elif method == 'half':
        data = z.half()
    elif method == 'difference':
        data = torch.cat([v[:, :1], v.diff(dim=1)], 1).half()
    elif method == 'feedback':
        state = torch.zeros_like(v[:, 0])
        data = torch.empty_like(v, dtype=torch.float16)
        for i in range(v.size(1)):
            word = (v[:, i] - state).half()
            state += word.double()
            data[:, i] = word
    else:
        raise ValueError(method)
    assert torch.isfinite(data).all()
    return data.contiguous().numpy().tobytes()


def reload(buf, method):
    dtype = torch.float32 if method == 'single' else torch.float16
    rows = torch.frombuffer(bytearray(buf), dtype=dtype).reshape(-1, 4)
    if method in ('difference', 'feedback'):
        return rows.double().cumsum(0).float()
    return rows.float()


def stored(z, method):
    data = emit(z, method)
    stride = z[0].numel() * (4 if method == 'single' else 2)
    assert len(data) == len(z)*stride
    return torch.stack([reload(data[j:j+stride], method) for j in range(0, len(data), stride)])


def price_panels(net, match):
    series = paths()
    unit = generated(rng(78192), 1, True)
    results = {}
    for name in [*series, 'prefix']:
        agg = {k: [] for k in ('half','difference','feedback','single','arithmetic')}
        if name == 'prefix':
            # Each actual input ends at t. Pad only after the writer. Padding is
            # never visible to an earlier item in causal compression or reading.
            groups = [[unit[:, :t].contiguous() for t in range(1,513)]]
        else:
            groups = [[x] for x in series[name].split(8)]
        for group in groups:
            width = group[-1].size(1)
            z = torch.cat([torch.nn.functional.pad(net.encode(x).view(len(x),-1,4),
                            (0,0,0,width-x.size(1))) for x in group])
            for key in agg:
                if key != 'arithmetic':
                    rows = stored(z,key)
                for j,x in enumerate(group):
                    if key == 'arithmetic':
                        y = target(stored(x,'half').double())
                    else:
                        part = rows[j:j+1,:x.size(1)] if name == 'prefix' else rows
                        y = net.decode(part.flatten(1))
                    agg[key].append(counts(y,x))
        results[name] = {k: totals(v) for k,v in agg.items()}
        if name in match['tests']:
            old = match['tests'][name]
            actual = results[name]['half']['raw']
            assert old.keys() == actual.keys()
            for k in old:
                assert abs(actual[k]-old[k]) <= 1e-7, (name,k,actual[k],old[k])
    return results
