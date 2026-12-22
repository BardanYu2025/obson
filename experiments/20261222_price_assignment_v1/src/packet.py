"""One prefix, one payload. Quantizer sees only a learned row through its frozen price map."""
import numpy as np
import torch
from torch import nn
from model import ohlc


def split_prices(p):
    o,h,l,c=p.unbind(-1)
    return torch.stack([c,o,h-torch.maximum(c,o),torch.minimum(c,o)-l],-1)


def levels(v):
    c,o,u,d=v.unbind(-1)
    return torch.stack([o,torch.maximum(o,c)+u,torch.minimum(c,o)-d,c],-1)


def coordinates(v):
    c,o,u,d=v.unbind(-1)
    return torch.stack([c,c-o,u,d],-1)/4.


def pack14(r):
    # Round to nearest FP16 magnitude with its last two mantissa bits cleared.
    # Use the two neighbouring retained words and compare in double, so no double rounding.
    x=r.detach().contiguous().double().numpy()
    a=abs(x)
    assert np.isfinite(a).all() and a.max()<65408.
    h=a.astype('<f2').view('<u2')
    lower=np.minimum(h & np.uint16(65532),31740).astype('<u2')
    higher=np.minimum(lower+4,31740).astype('<u2')
    base=lower.view('<f2').astype('f8')
    peak=higher.view('<f2').astype('f8')
    code=np.where(a-base<=peak-a,lower,higher).astype('u8')>>2
    code|=np.signbit(x).astype('u8')<<13
    total=(code<<np.array([0,14,28,42],dtype='u8')).sum(-1,dtype='u8')
    return total.astype('<u8').view('u1').reshape(*x.shape[:2],8)[:,:,:7].copy()


def unpack14(words):
    a=np.zeros((*words.shape[:2],8),dtype='u1')
    a[:,:,:7]=words
    c=a.view('<u8')>>np.array([0,14,28,42],dtype='u8')
    h=((c&16383)<<2).astype('<u2').view('<f2')
    return torch.from_numpy(h.astype('f4'))


class Bank(nn.Module):
    def __init__(self,style,initial):
        super().__init__()
        self.style=style
        self.policy="original"
        self.unit=False
        self.words=nn.Parameter(initial.clone())
        # Preserve rare jumps with a shared fixed reserve from the arithmetic control.
        from baselines import book
        self.register_buffer('reserve',split_prices(torch.from_numpy(book()[240:])))
        self.key=nn.Linear(5,8)
        self.value=nn.Linear(5,8)
        self.query=nn.Parameter(torch.randn(8)/8**.5)
        self.rate=nn.Linear(8,1,bias=False)
        nn.init.zeros_(self.rate.weight)

    def correction(self,history):
        # All entries are features of previously transmitted indices. Empty slots are zero.
        k=torch.tanh(self.key(history))
        v=torch.tanh(self.value(history))
        w=(k@self.query).softmax(-1)
        pooled=(w[...,None]*v).sum(-2)
        return self.rate(pooled).squeeze(-1).tanh().exp()

    def scale(self,h,base):
        corr=self.correction(h)
        if self.unit:
            return torch.ones_like(base)
        return base*(corr if self.style=='attention' else 1+0*corr)

    def physical(self,obs,i,rec,s,mode):
        # Causal selection in actual OHLC units. Only the frozen decoded price is visible.
        truth=levels(obs[:,i])-rec[:,None]
        def cost(words,scale):
            price=levels(words)
            error=sum((scale*price[:,j]-truth[:,j,None]).abs() for j in range(4))
            if mode=='step':
                dc=obs[:,i,0]
                if i:
                    dc=dc-obs[:,i-1,0]
                error=error+(scale*price[:,3]-dc[:,None]).abs()
            return error
        return torch.cat([cost(self.words,s[:,None]),cost(self.reserve,1.)],1).argmin(1)

    def gather(self,k,s):
        regular=self.words[k.clamp_max(239)]
        return torch.where((k<240)[:,None],regular*s[:,None],self.reserve[(k-240).clamp_min(0)])

    @staticmethod
    def score(x,words,s):
        return (x@words.T)*s[:,None]-.5*s[:,None].square()*words.square().sum(1)

    def choose(self,x,s):
        a=self.score(x,self.words,s)
        b=self.score(x,self.reserve,torch.ones_like(s))
        return torch.cat([a,b],1).argmax(1)

    @torch.no_grad()
    def scan(self,observed=None,indices=None,examples=False):
        # In receive mode even the existence of observed prices is forbidden.
        assert (observed is None)!=(indices is None)
        n,t=(observed if observed is not None else indices).shape[:2]
        rec=torch.zeros(n)
        base=torch.ones(n)
        history=torch.zeros(n,16,5)
        out=torch.empty(n,t,4)
        codes=torch.empty(n,t,dtype=torch.uint8)
        if examples:
            assert observed is not None
            saved=[torch.empty(n,t,*shape) for shape in [(16,5),(),(4,)]]
        for i in range(t):
            scale=self.scale(history,base)
            if observed is not None:
                q=observed[:,i].clone()
                # Equal average of the errors in absolute prices and in one-step changes.
                ref=(rec+observed[:,i-1,0])*.5 if i else rec
                q[:,:2]-=ref[:,None]
                if self.policy=='original':
                    k=self.choose(q,scale)
                    if not examples:
                        # Diagnostic only, compare three choices at exactly the same history.
                        m=self.physical(observed,i,rec,scale,'price')
                        z=self.physical(observed,i,rec,scale,'step')
                        if i==0:
                            local=torch.zeros(3,3,dtype=torch.float64)
                        for j,which in enumerate((k,m,z)):
                            pred=self.gather(which,scale)
                            pred[:,:2]+=rec[:,None]
                            err=abs(levels(pred)-levels(observed[:,i]))
                            delta=pred[:,0]-rec-observed[:,i,0]
                            if i:
                                delta+=observed[:,i-1,0]
                            local[j,0]+=err.double().mean(1).sum()
                            local[j,1]+=delta.double().abs().sum()
                            local[j,2]+=(which!=k).sum()
                else:
                    assert not examples
                    k=self.physical(observed,i,rec,scale,self.policy)
                if examples:
                    saved[0][:,i]=history
                    saved[1][:,i]=base
                    saved[2][:,i]=q
            else:
                k=indices[:,i].long()
            codes[:,i]=k
            a=self.gather(k,scale)
            out[:,i]=a
            out[:,i,:2]+=rec[:,None]
            rec=out[:,i,0]
            span=(a[:,0]-a[:,1]).abs()+a[:,2]+a[:,3]
            amp=torch.maximum(span,a[:,0].abs())
            # Features computed *before* the next key, entirely from decoded values.
            hf=torch.cat([a,span[:,None]],1)
            feat=(hf/(base[:,None]*8.)).asinh()
            history=torch.cat([history[:,1:],feat[:,None]],1)
            base=((15*base+amp/8.)/16.).clamp(.25,8.)
        if examples:
            return [v.flatten(0,1) for v in saved]+[codes.long().flatten()]
        if observed is not None and self.policy=='original':
            self.local=(local/(n*t)).tolist()
        return codes,out

    @torch.no_grad()
    def send(self,observed):
        k,y=self.scan(observed=observed)
        return k.numpy().tobytes(),y

    @torch.no_grad()
    def receive(self,data,n,t):
        assert len(data)==n*t
        k=torch.from_numpy(np.frombuffer(data,dtype='u1').reshape(n,t).copy())
        return self.scan(indices=k)[1]


def decode_rows(net,z):
    return net.decode(z.flatten(1))


def neural(net,x):
    z=torch.cat([net.encode(b).reshape(len(b),-1,4) for b in x.split(16)])
    p=torch.cat([ohlc(decode_rows(net,b)).float() for b in z.split(16)])
    return z,split_prices(p)


def affine(y,m):
    return coordinates(y)@m[:4]+m[4]


def fit_map(z,obs):
    y=coordinates(obs).reshape(-1,4).double()
    a=torch.cat([y,torch.ones_like(y[:,:1])],1)
    m=torch.linalg.lstsq(a,z.reshape(-1,4).double(),driver='gels').solution
    assert torch.isfinite(m).all()
    return m.float()


def transmit(bank,z,obs,m):
    n,t=obs.shape[:2]
    payload,approx=bank.send(obs)
    coded=pack14(z-affine(approx,m))
    front=np.frombuffer(payload,dtype='u1').reshape(n,t)
    # One 8*t-byte state per batch element. No hidden length, scale or price passed.
    return [a.tobytes()+b.tobytes() for a,b in zip(front,coded)]


def reload(bank,packets,m):
    t=len(packets[0])//8
    assert all(len(p)==8*t for p in packets)
    visible=b''.join(p[:t] for p in packets)
    sm=bank.receive(visible,len(packets),t)
    extra=np.frombuffer(b''.join(p[t:] for p in packets),dtype='u1').reshape(len(packets),t,7)
    residual=unpack14(extra)
    return sm,affine(sm,m)+residual
