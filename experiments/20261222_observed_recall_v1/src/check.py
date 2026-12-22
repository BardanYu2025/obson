"""Constructive and differential tests. No optimizer or test-time tuning."""
import torch
from functions import rng,generated,levels
from model import PLAN,Recall,consider,increments,target,price_loss,per_bar,save
from testbed import repeated,scenarios,track,packed


def by_loop(q,k,v,mode):
    a=[]
    for i in range(q.shape[1]):
        x=k[:,:i+1]
        b=v[:,:i+1]
        u=q[:,i:i+1]
        if mode=='point':
            y=b[:,-1:]
        elif mode=='sum':
            y=b.sum(1,keepdim=True)
        elif mode=='ridge':
            # Independent value-space solve via the smaller time-domain dual.
            eye=torch.eye(i+1,dtype=q.dtype)
            y=u @ x.mT @ torch.linalg.solve(x@x.mT+PLAN['penalty']*eye,b)
        else:
            score=u @ x.mT / 2
            if mode in ('mass','soft'):
                score=score.softmax(-1)*(i+1 if mode=='mass' else 1)
            y=score@b
        a.append(y)
    return torch.cat(a,1)


def algebra(mode):
    data=[torch.randn(2,17,d,dtype=torch.double,requires_grad=True) for d in (4,4,8)]
    a=consider(*data,mode)
    b=by_loop(*data,mode)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    g=torch.randn_like(a)
    ga=torch.autograd.grad((a*g).sum(),data,allow_unused=True)
    gb=torch.autograd.grad((b*g).sum(),data,allow_unused=True)
    for lhs,rhs in zip(ga,gb):
        if lhs is None:
            assert rhs is None
        else:
            torch.testing.assert_close(lhs,rhs,atol=1e-9,rtol=1e-9)
    return float((a-b).abs().max().detach())


@torch.no_grad()
def construct(mode):
    # Deliberately set parameters to exhibit a solution, never used during training.
    m=Recall(mode).double()
    for p in m.parameters():
        p.zero_()
    eye=torch.eye(4,dtype=torch.double)
    m.token[0].weight[:4]=eye
    m.value.weight[0,0]=1
    if mode=='linear':
        m.key.bias[0]=1
        m.query.bias[0]=2
    if mode=='ridge':
        m.key.bias[0]=.001
        m.query.bias[0]=1000
    m.store.weight[0,64]=1
    m.store.weight[1,0]=1
    m.store.weight[1,1]=-1
    m.store.weight[2,2]=m.store.weight[3,3]=1
    m.read[0].weight[:4]=eye
    m.read[2].weight[:,:4]=eye
    x=generated(rng(334),4,True).double()
    y=m.decode(m.encode(x))
    val=target(x)
    if mode=='ridge':
        val[...,0]/=1+torch.arange(1,513,dtype=val.dtype)*1e-6
    if mode=='soft':
        val[...,0]/=torch.arange(1,513,dtype=val.dtype)
    if mode=='point':
        val[...,0]=x[...,0]
    torch.testing.assert_close(y,val,rtol=1.e-9,atol=1.e-9)
    return float((y-target(x)).abs().max())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(32815)
    y=torch.randn(3,45,4,dtype=torch.double,requires_grad=True)
    x=generated(rng(119),3,length=45).double()
    assert torch.allclose(increments(target(x)),x)
    torch.testing.assert_close(target(x)[...,0],levels(x)[...,3])
    explicit=sum((per_bar(y[:,:t],x[:,:t])/(torch.arange(45,45-t,-1,dtype=x.dtype))).sum(1)
                 for t in range(1,46)).mean()/45
    usual=price_loss(y,x)
    torch.testing.assert_close(explicit,usual)
    torch.testing.assert_close(torch.autograd.grad(explicit,y)[0],torch.autograd.grad(usual,y)[0])
    checks={}
    for mode in PLAN['arms']:
        error=algebra(mode)
        witness=construct(mode)
        net=Recall(mode).double()
        a=x.clone().requires_grad_(True)
        output=net.decode(net.encode(a))
        small=net.decode(net.encode(x[:,:13]))
        torch.testing.assert_close(small,output[:,:13],rtol=1e-9,atol=1e-9)
        grad=torch.autograd.grad(output[:,12].sum(),a)[0]
        assert grad[:,13:].count_nonzero()==0
        if mode=='point':
            assert grad[:,:12].count_nonzero()==0
        z,sha=packed(net.encode(x))
        z2=z.view(3,45,4)[:,12:13].flatten(1)
        torch.testing.assert_close(net.decode(z.double())[:,12:13],net.decode(z2.double()))
        assert len(sha)==64
        slope=torch.ones(1,512,4,dtype=x.dtype)
        if mode in ('point','soft'):
            out=net.decode(net.encode(slope))
            torch.testing.assert_close(out,out[:,:1].expand_as(out))
        checks[mode]=dict(identity_error=error,constructed_max_coordinate_error=witness)
    base=repeated().double()
    for name,alt in scenarios(base).items():
        assert track(target(base),target(alt),base,alt)['rate']==1
        assert track(target(base),target(base),base,alt)['rate']==0
    # A constant, repeated key cannot distinguish two associated values.
    q=torch.ones(1,2,1,dtype=torch.double)
    value=torch.tensor([[[1.],[5.]]],dtype=q.dtype)
    assert abs(float(consider(q,q,value,'ridge')[0,1,0])-2)<1e-10
    save('checks',checks)
    print('Constructive, dual, causal, field, change and gradient checks passed',checks)


if __name__=='__main__':
    main()
