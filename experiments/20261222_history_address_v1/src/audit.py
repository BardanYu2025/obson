"""Untrained contract checks, no market data and no fitting."""
import torch
from codec import emit, reload, stored
from search import panel, scores, same
from model import save, Recall, target
from functions import rng, generated


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(169)
    x,q,pos,which = panel(8)
    for i,(s,t) in enumerate(pos.tolist()):
        left,right = x[i,0,s:s+64],x[i,0,t:t+64]
        assert sorted(left.tolist()) == sorted(right.tolist())
        assert torch.equal(left[-16:],right[-16:])
        assert not torch.equal(left,right)
        assert left[:48,0].sum()==right[:48,0].sum()==0
        for j in range(4):
            slot = pos[i,which[i,j]].item()
            assert torch.equal(x[i,j,slot:slot+64],q[i,0])
            assert sorted(x[i,j,[s+64,t+64],2].tolist()) == [1.,4.]
            assert x[i,j,s+64,2] != x[i,j^1,s+64,2]
            assert x[i,j,s+64,2] == x[i,j^2,s+64,2]
            assert which[i,j^2]!=which[i,j]
    rows = x.flatten(0,1)
    cue = q[:,0].repeat_interleave(4,0)
    s = scores(rows,cue,64)
    key = pos.repeat_interleave(4,0).gather(1,which.flatten()[:,None]).flatten()
    assert torch.equal(s.argmax(1),key)
    assert same(stored(rows,'half'),pos,1).all()
    assert same(stored(rows,'half'),pos,16).all()
    assert not same(stored(rows,'half'),pos,64).any()
    raw = generated(rng(166),2)
    vals = target(raw)
    for fmt in ('half','single','feedback','difference'):
        packed = emit(vals,fmt)
        stride = 16 if fmt=='single' else 8
        assert len(packed)==stride*512*2
        out = stored(vals,fmt)
        assert torch.equal(out[0],reload(packed[:stride*512],fmt))
        prefix = emit(vals[:1,:131],fmt)
        assert prefix==packed[:131*stride]
        assert torch.equal(out[0,:131],reload(prefix,fmt))
        if fmt=='feedback':
            words = torch.frombuffer(bytearray(packed),dtype=torch.float16).double().view(2,512,4)
            state = words.cumsum(1)
            prev = torch.cat([torch.zeros_like(state[:,:1]),state[:,:-1]],1)
            innovation = vals.double()-prev
            assert torch.equal(innovation.half().double(),words)
            assert torch.equal(state-vals.double(),words-innovation)
    for mode in ('sum','mass'):
        net=Recall(mode)
        other=raw.clone()
        other[:,131:]*=-1
        assert torch.equal(net.encode(raw)[:,:524],net.encode(other)[:,:524])
    save('audit',dict(swapped=8,exact_address_control=32,causal_writer=True,
                      feedback_identity=True,independent_serialization=True))
    print('Synthetic contract checks passed')


if __name__=='__main__':
    main()
