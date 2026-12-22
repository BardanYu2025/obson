"""Synthetic release checks. No updates."""
import torch
from model import save
from study import initial
from packet import Bank,pack14,unpack14,transmit,reload
import numpy as np


def main():
    torch.set_num_threads(1)
    torch.manual_seed(87)
    book=Bank("attention",initial())
    torch.nn.init.normal_(book.rate.weight,0,.1)
    query=torch.randn(71,4)*6
    scale=torch.rand(71)*3+.06
    all_words=torch.cat((book.words[None]*scale[:,None,None],
                         book.reserve[None].expand(len(scale),-1,-1)),1)
    exact=(all_words-query[:,None]).square().sum(2).argmin(1)
    assert torch.equal(exact,book.choose(query,scale))
    v=torch.randn(5,65,4)
    m=torch.randn(5,4)
    half=unpack14(pack14(v))
    assert torch.equal(half,unpack14(pack14(half)))
    assert ((half-v).abs()<=v.abs()/512+2e-7).all()
    expected=all_words
    from packet import levels
    cost=(levels(expected)-levels(query[:,None])).abs().sum(-1)+abs(expected[:,:,0]-query[:,0,None])
    assert torch.equal(book.physical(query[:,None],0,torch.zeros_like(scale),scale,'step'),cost.argmin(1))
    book.policy='step'
    p=transmit(book,v,v,m)
    a,b=reload(book,p,m)
    assert len(p)==5 and len(p[0])==520
    u=v.clone()
    u[:,22:]+=23
    p2=transmit(book,u,u,m)
    for i,j in zip(p,p2):
        assert i[:22]==j[:22] and i[65:65+7*22]==j[65:65+7*22]
    h,k=reload(book,p[:1],m)
    delta=float((h-a[:1]).abs().max())
    assert delta<.01
    # A wrong preview with the identical 7-byte tail must alter the full read.
    _,wrong=reload(book,[p[1][:65]+p[0][65:]],m)
    assert (wrong-k).abs().max()>0
    book.policy='original'
    hist,s,q,ids=book.scan(observed=v,examples=True)
    y=book.gather(ids,book.scale(hist,s))
    (y-q).square().mean().backward()
    grad={name:float(p.grad.norm()) for name,p in book.named_parameters()}
    assert all(np.isfinite(v) for v in grad.values()) and grad['words']>0 and grad['rate.weight']>0
    save('audit',dict(causal=True,nearest=True,bytes=520,drift=delta,grad=grad))
    print('Packet, nearest word, causal, receiver and gradient checks passed')


if __name__=='__main__':
    main()
