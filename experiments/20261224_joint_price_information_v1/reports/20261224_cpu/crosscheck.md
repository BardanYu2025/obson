# 独立复算

使用原冻结输入和分期重新建立三种周期的窗口。独立从四种实际组合的计数得到概率。分组改用低位优先编码，早段顺序基准由各方向计数计算。评分改用三个正交对比的平方误差。三根题改为直接对带权设计矩阵做奇异值分解，避免复用正规方程。主程序只引用文件校验，不导入其评测函数。使用原 28 日整块重抽。

已在仓库根目录复算 3 个周期、2 个题型、各 23 个非空块。各方法分块均值、年度差和区间端点在绝对 1e−11 内一致。中期读数系数绝对差在 1e−8 内。该复算用于检查算术，使用同一批历史，不提供新验收样本。

~~~bash
J=experiments/20261224_joint_price_information_v1
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
export PYTHONPATH="$PWD/$J" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python - "$M" <<'PY'
from pathlib import Path
import sys
import numpy as np
from src.identity import ROOT, sha, read, verify
folder = Path(sys.argv[1])
v = read(ROOT/'reports/20261224_cpu/result.json')
assert v['release']==verify()
for f,m in read(ROOT/'configs/tape.json').items():
    assert m['sha256']==sha(folder/f)
data=np.memmap(folder/'bars.i8', mode='r', dtype='<i8').reshape(-1,5)
runs=read(folder/'runs.json')
def date(day):return int(np.datetime64(day, 'm').astype('int64'))
limits=list(map(date,['2019-01-01','2021-01-01','2022-10-01']))
def sign(x):return (x>0).astype(int)-(x<0).astype(int)
def test(period,r):
    n=int(period)
    stages=[[],[],[]]
    nameid={}
    for symbol,contract,step,part,start,length in runs:
        if part!='train' or step!=n:continue
        for i in range(start,start+length-511,512):
            j=sum(int(data[i,0])>=limit for limit in limits)
            if j==sum(int(data[i+511,0]+n-1)>=limit for limit in limits):
                stages[j].append((i,nameid.setdefault(symbol,len(nameid))))
    def arrays(pix):
        end=[]
        keys=[]
        for i,symbol in pix:
            dt,o,h,l,c=data[i:i+512].T
            u=h-np.maximum(c,o)
            d=np.minimum(o,c)-l
            assert (u>=0).all() and (d>=0).all()
            y=sign(u-d)
            positives=int((y[:256]==1).sum())
            negatives=int((y[:256]==-1).sum())
            agreement=int((y[:255]*y[1:256]).sum())
            expected=(positives*(positives-1)+negatives*(negatives-1)-2*negatives*positives)
            g=int(agreement*256>expected)
            end.append(dt[-1]+n-1)
            w=(y[320:-1]*y[321:]!=0)&(np.diff(dt[320:])==n)
            j=np.flatnonzero(w)+320
            a=sign(c[j]-o[j])
            b=sign(c[j+1]-o[j+1])
            mid=sign(o[j+1]-o[j]+c[j+1]-c[j])
            length=sign(h[j+1]-h[j]+l[j]-l[j+1])
            shape=40+a+3*b+9*mid+27*length
            code=(y[j]==1)*2+(y[j+1]==1)
            keys.append(np.stack([np.full_like(j,len(end)-1),j,shape,
                                  shape+symbol*81,np.full_like(j,g),code],1))
        rows,t,k,h,g,q=np.vstack(keys).T
        triples=np.flatnonzero((np.diff(rows)==0)&(np.diff(t)==1))
        return np.array(end),rows,k,h,g,q,triples
    end,row,k,h,g,q,tri=arrays(stages[0])
    def freqs(keys,n):
        return np.bincount(4*keys+q,minlength=n*4).reshape(-1,4)
    size=81*len(nameid)
    T=freqs(h,size)
    U=freqs(k,81)
    missing=(U.sum(1)==0)
    U[missing]=T.sum(0)
    missing=(T.sum(1)==0)
    T[missing]=U[np.arange(size)[missing]%81]
    L=freqs(h+g*size,size*2)
    missing=(L.sum(1)==0)
    L[missing]=T[np.arange(size*2)[missing]%size]
    # Use direct four-cell frequency counts, not products of realized labels.
    def known(tbl):
        return tbl@np.array([[-1,-1,1],[-1,1,-1],[1,-1,-1],[1,1,1]])/tbl.sum(1)[:,None]
    tm=known(T)
    add=known(L)[:,2]
    assert [len(q),len(tri)]==r['counts'][0]['cases']
    stats=[]
    for stage in [1,2]:
        end,row,k,h,g,q,tri=arrays(stages[stage])
        assert [len(q),len(tri)]==r['counts'][stage]['cases']
        pairw=np.bincount(row,minlength=len(end))
        triplew=np.bincount(row[tri],minlength=len(end))
        p1,p2,product=tm[h].T
        c=add[h+size*g]
        c=np.minimum(1-abs(p1-p2),np.maximum(c,abs(p1+p2)-1))
        s=[[],[]]
        for arm,mixed in enumerate((p1*p2,product,c)):
            obs=np.column_stack([p1,p2,mixed]).astype('f4').astype(float)
            design=np.column_stack((np.ones(len(tri)),obs[tri],obs[tri+1]))
            y=((q[tri]==1)&(q[tri+1]==2))|((q[tri]==2)&(q[tri+1]==1))
            if stage==1:
                # Direct weighted least squares by SVD, without forming X'X.
                weights=1/np.sqrt(triplew[row[tri]])
                coef=np.linalg.lstsq(design*weights[:,None],y*weights,rcond=1e-5)[0]
                np.testing.assert_allclose(coef,r['readers'][arm],atol=1e-8,rtol=0.)
                stats.append(coef)
            else:
                # Orthogonal contrast identity for four-cell Brier loss.
                err=np.sum((obs-np.array([[-1,-1,1],[-1,1,-1],[1,-1,-1],[1,1,1]])[q])**2,axis=1)/4
                s[0].append(np.bincount(row,weights=err,minlength=len(end))/np.maximum(1,pairw))
                s[1].append(np.bincount(row[tri],weights=(design@stats[arm]-y)**2,minlength=len(end))/np.maximum(1,triplew))
    for j,ok in enumerate([pairw>0,triplew>0]):
        res=r[['pair','triple'][j]]
        values=np.stack(s[j],axis=1)[ok]
        blocks=(end[ok]-limits[1])//(1440*28)
        unique=np.unique(blocks)
        block_sums=np.stack([values[blocks==b].sum(0) for b in unique])
        counts=np.array([(blocks==b).sum() for b in unique])
        np.testing.assert_allclose(block_sums/counts[:,None],np.array(res['blocks'])[:,2:]/counts[:,None],rtol=0,atol=1e-11)
        ix=np.random.default_rng(241228).integers(len(counts),size=(10000,len(counts)))
        for col,method in enumerate(['joint','past']):
            delta=values[:,col]-values[:,col+1]
            vals=(block_sums[:,col]-block_sums[:,col+1])[ix].sum(1)/counts[ix].sum(1)
            info=res['deltas'][method]
            year=end[ok]<date('2022-01-01')
            np.testing.assert_allclose([delta[year].mean(),delta[~year].mean(),*np.quantile(vals,[.025,.975])],info['by_year']+info['interval'],rtol=0,atol=1e-11)
        print('Verified',period,j,len(unique),values.mean(0))
for period,r in v['periods'].items():test(period,r)
PY
~~~
