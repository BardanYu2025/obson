"""Prices in log basis points relative to the first open. No fitted model."""
import numpy as np


def book():
    dc=np.array([-24,-14,-8,-5,-3,-2,-1,0,1,2,3,5,8,14,24])
    r,u,d=np.stack(np.meshgrid(dc,[0,2,5,12],[0,2,5,12],indexing='ij')).reshape(3,-1)
    regular=np.stack([0*r,np.maximum(r,0)+u,np.minimum(r,0)-d,r],-1)
    large=np.array([20,35,60,100,175,300,525,950])
    escape=np.r_[-large,large][:,None]*np.ones((1,4))
    return np.vstack((regular,escape)).astype('f4')


def scale_update(s,delta):
    # Use the last *read* range or absolute change, never the underlying price.
    sample=np.maximum(delta[:,1]-delta[:,2],np.abs(delta[:,3]))
    return np.clip((15*s+sample/8)/16,.25,8.)


def score(query,keys):
    # Exact squared error ranking, omitting the query-only constant.
    return query@keys.T-.5*(keys*keys).sum(1)


def quantize(p,mode):
    n,t=p.shape[:2]
    close=np.zeros(n)
    s=np.ones(n)
    z=np.zeros((n,t),dtype=np.uint8)
    bank=book()
    curve=np.sinh(np.arange(-127,128)*np.arcsinh(2048.)/127)
    mids=(curve[:-1]+curve[1:])*.5
    for j in range(t):
        a=p[:,j]-close[:,None]
        if mode=='close':
            z[:,j]=mids.searchsorted(a[:,3])
            close+=curve[z[:,j]]
        else:
            r=score((a/s[:,None]).astype('f4'),bank[:240])*s[:,None]**2
            e=score(a.astype('f4'),bank[240:])
            k=np.concatenate([r,e],1).argmax(1)
            z[:,j]=k
            shift=bank[k]*np.where(k<240,s,1.)[:,None]
            close+=shift[:,3]
            if mode=='adaptive':
                s=scale_update(s,shift)
    assert z.nbytes==n*t
    return z.tobytes()


def recover(data,n,t,mode):
    bank=book()
    z=np.frombuffer(data,dtype='u1').reshape(n,t)
    s=np.ones(n)
    y=np.zeros((n,t,4))
    close=np.zeros(n)
    curve=np.sinh(np.arange(-127,128)*np.arcsinh(2048.)/127)
    for j in range(t):
        k=z[:,j]
        if mode=='close':
            v=curve[k]
            shift=np.stack([0*v,np.maximum(v,0),np.minimum(v,0),v],-1)
        else:
            shift=bank[k]*np.where(k<240,s,1.)[:,None]
        y[:,j]=close[:,None]+shift
        close=y[:,j,3]
        if mode=='adaptive':
            s=scale_update(s,shift)
    return y


def bars(p,mode):
    # Allow whole-window rivals to see complete groups in the observed prefix.
    n,t=p.shape[:2]
    assert t%8==0
    r=p.reshape(n,-1,8,4)
    if mode=='candle':
        oh=np.stack([r[:,:,0,0],r[:,:,:,1].max(2),r[:,:,:,2].min(2),r[:,:,-1,3]],2)
        buf=oh.astype('<f2').tobytes()
        x=np.frombuffer(buf,dtype='<f2').reshape(n,-1,4).astype('f8')
        result=np.repeat(x,8,axis=1)
        # Linear body. Group high/low are broadcast because intragroup addresses are absent.
        f=np.arange(8)/8
        path=x[:,:,0,None]+(x[:,:,3]-x[:,:,0])[:,:,None]*f
        result[...,0]=path.reshape(n,-1)
        result[...,3]=np.concatenate([path[:,:,1:],x[:,:,3,None]],2).reshape(n,-1)
    else:
        assert mode=='extrema'
        c=r[...,3]
        val=np.stack((c.max(2),c.min(2),c[:,:,-1]),-1).astype('<f2')
        ids=np.stack((c.argmax(2),c.argmin(2)),-1).astype('u1')
        buf=val.tobytes()+ids.tobytes()
        x=np.frombuffer(buf,dtype='<f2',count=val.size).reshape(-1,3).astype('f8')
        addr=np.frombuffer(buf,dtype='u1',offset=val.nbytes).reshape(-1,2)
        prev=np.column_stack([np.zeros(n),x[:,2].reshape(n,-1)[:,:-1]]).ravel()
        # Interpolate through first attainment of each high/low close, then endpoint.
        left=np.zeros_like(prev)
        right=np.full_like(prev,8.)
        a=prev.copy()
        b=x[:,2].copy()
        outputs=[]
        for i in range(1,9):
            left.fill(0)
            right.fill(8)
            a[:]=prev
            b[:]=x[:,2]
            for k in (0,1):
                ix=addr[:,k]+1.
                use=(left<ix)&(ix<=i)
                left[use],a[use]=ix[use],x[use,k]
                use=(i<ix)&(ix<right)
                right[use],b[use]=ix[use],x[use,k]
            outputs.append(a+(b-a)*(i-left)/np.maximum(1.,right-left))
        c=np.stack(outputs,-1).reshape(n,t)
        o=np.column_stack([np.zeros(n),c[:,:-1]])
        result=np.stack([o,np.maximum(o,c),np.minimum(o,c),c],-1)
    assert len(buf)==n*t
    return result


def totals(x,y):
    # All counts grouped by the parent window. Only middle positions count for turns.
    def turn(p):
        d=np.diff(p[...,3],axis=1)
        return ((d[:,:-1]>.5)&(d[:,1:]<-.5)).astype(int)-((d[:,:-1]<-.5)&(d[:,1:]>.5))
    a,b=turn(x),turn(y)
    e=abs(x-y)
    gap=abs(x[:,1:,0]-x[:,:-1,3])>5
    def order(p):
        block=p[...,3].reshape(len(x),-1,16)
        return np.sign(block.argmax(2)-block.argmin(2))
    true,est=order(x),order(y)
    assert np.isfinite(y).all() and (y[:,:,1]>=np.maximum(y[:,:,0],y[:,:,3])-1e-8).all()
    assert (y[:,:,2]<=np.minimum(y[:,:,0],y[:,:,3])+1e-8).all()
    return dict(mae=e.mean((1,2)),close=e[...,3].mean(1),joint=(e.max(2)<=5).mean(1),
                turns=(a!=0).sum(1),hits=((a!=0)&(a==b)).sum(1),
                neg=(a==0).sum(1),false=((a==0)&(b!=0)).sum(1),
                gaps=gap.sum(1),gaps_ok=(gap&(e[:,1:].max(2)<=5)).sum(1),
                ordered=(true!=0).sum(1),right=((true!=0)&(true==est)).sum(1))


def combine(stats):
    s={k:float(v.sum()) for k,v in stats.items()}
    m={k:float(stats[k].mean()) for k in ('mae','close','joint')}
    m.update(raw=s,p95=float(np.quantile(stats['mae'],.95)))
    for key,a,b in [('recall','hits','turns'),('fpr','false','neg'),('gap','gaps_ok','gaps'),
                    ('order','right','ordered')]:
        m[key]=s[a]/s[b] if s[b] else None
    return m
