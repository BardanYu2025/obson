"""Artificial-only algebra, gradients, byte boundaries and quadrant audit."""
import torch
from codec import emit,reload
from functions import generated,rng,digest
from model import PLAN,Recall,price_loss,shear,save,target
from probe import four,rule,summaries


def algebra(net):
    z=torch.randn(2,31,4,dtype=torch.double,requires_grad=True)
    w=net.write_mix.double()
    written=shear(z,w,'joint',1)
    left,right=z.chunk(2,-1)
    q,k=[torch.nn.functional.rms_norm(op(left),(8,),eps=1e-6) for op in (w.q,w.k)]
    mask=torch.ones(31,31,dtype=torch.bool).triu(1)
    score=(q@k.transpose(1,2))/8**.5
    probs=score.masked_fill(mask,-torch.inf).softmax(-1)
    reference=right+.1*w.out(probs@w.v(left))
    top=written[...,2:]
    weights=torch.randn_like(top)
    grad=lambda r:torch.autograd.grad((r*weights).sum(),(z,*w.parameters()))
    gradient=max(float((a-b).abs().max()) for a,b in zip(grad(reference),grad(top)))
    with torch.no_grad():
        err=float((reference-top).abs().max())
        inverse=float((shear(written,w,'joint',-1)-z).abs().max())
    assert max(err,inverse,gradient)<1.e-10
    return dict(error=err,gradient=gradient,possible_inverse=inverse)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(817)
    check=algebra(Recall("joint"))
    audits={}
    x=generated(rng(8821),2,length=100)
    alt=x.clone()
    alt[:,49:]=generated(rng(9321),2,length=51)
    for arm in PLAN['arms']:
        torch.manual_seed(261)
        net=Recall(arm)
        assert net.read_mix.out.weight.data_ptr()!=net.write_mix.out.weight.data_ptr()
        with torch.no_grad():
            xs=net.encode(x).reshape(2,100,4)
            ys=net.encode(alt).reshape(2,100,4)
            assert torch.equal(xs[:,:49],ys[:,:49])
            forged=xs.clone()
            forged[:,49:]+=torch.randn_like(forged[:,49:])
            read=lambda z:net.decode(z.flatten(1))
            assert torch.equal(read(forged)[:,:49],read(xs)[:,:49])
            for storage in ('feedback','half'):
                buff=emit(xs[:1],storage)
                assert len(buff)==800
                assert buff[:392]==emit(xs[:1,:49],storage)
                assert torch.equal(reload(buff,storage)[:49],reload(buff[:392],storage))
            err=float((net.decode(net.encode(x[:,:49]))-read(xs)[:,:49]).abs().max())
            assert err<1.e-4
        loss=price_loss(net(x),x)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        grad={name:sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
              for name,m in net.named_children()}
        assert (grad['write_mix']>0)==(arm in ('mean','joint'))
        assert (grad['read_mix']>0)==(arm in ('mean','joint','reader'))
        assert (grad['late_v']>0)==(arm=='late')
        assert (grad['value']>0)==(arm!='late')
        audits[arm]=dict(init=digest(net),grad=grad,cut_error=err)
    assert len({v['init'] for v in audits.values()})==1
    path,loc=four(20,154,True)
    assert rule(target(path.double()),loc)==20
    levels=summaries(target(path.double()),loc).reshape(20,4,-1)
    interaction=levels[:,0]+levels[:,3]-levels[:,1]-levels[:,2]
    assert interaction.abs().max()<1.e-9
    save('audit',dict(causal=True,arms=audits,algebra=check,
                      max_linear_interaction=float(interaction.abs().max())))
    print('Passed causal, inverse representability, derivative, storage and four-way checks',check)


if __name__=='__main__':
    main()
