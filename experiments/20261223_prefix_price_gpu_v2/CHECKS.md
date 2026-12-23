# 单行读价审计的人工反例与构造

2026-12-23。以下片段仅用于人工行情复核。每段分别在仓库根目录以本实验目录为 PYTHONPATH 在 CPU 运行。前两个影线探针可在原版与修订版上分别运行。无训练数据、权重或外部网络。人工构造改变了内存里的参数，正式训练不会导入这些片段，也不从这种初始化起步。

## 按实际截止时间截断输入，检查跨样本与未来导数

相同样例放在不同批槽位的差异不能用来断言未来泄漏。cuts 里的五项依次是收盘位置、跨槽不相等坐标数、对未来和对另一母窗的最大绝对梯度、本窗可见部分梯度范数。梯度针对一个固定投影。两个编码路径的差异不代表预测对真实价格的误差。

~~~python
import numpy as np,torch,json
from src.net import Model,factors
from src.inference import encode,read
from src.trace import bytes32
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
dev=torch.device('cpu')
def sample():
    gen=torch.Generator().manual_seed(7123)
    op=9000+torch.randint(-10,11,(1,512),generator=gen).cumsum(1).double()
    c=op+torch.randint(-7,8,(1,512),generator=gen)
    return torch.stack((op,torch.maximum(op,c)+1,torch.minimum(op,c)-2,c),2)
p=sample()
for seed in (381,382):
    torch.manual_seed(seed)
    m=Model().eval()
    a=dict(seed=seed)
    with torch.no_grad():
        f,_,o=factors(p,5.)
        rows=[]
        for lo in range(0,512,8):
            rows.append(m.encoder(f[:,:lo+8],o,lo))
        u=torch.cat(rows,1)[0]
        solo=torch.cat([encode(m,p[:,:k],5.) for k in range(1,513)])
        a['max_rel_l2']=float(((u-solo).norm(dim=1)/solo.norm(dim=1)).max())
        a['lengths_changed_by_batching']=0
        a['max_bp_difference']=0.
        a['tested_bars']=0
        for j in range(0,512,8):
            x=torch.from_numpy(bytes32(u[j:j+8]))
            y,n=read(m,x,5.)
            for k in range(8):
                w,jj=read(m,solo[j+k:j+k+1],5.)
                h=min(int(jj),int(n[k]))
                a['lengths_changed_by_batching']+=int(n[k]!=jj.item())
                a['max_bp_difference']=max(a['max_bp_difference'],float(torch.abs(1e4*torch.log(w[0,:h]/y[k,:h])).max()))
                a['tested_bars']+=1
    a['cuts']=[]
    for at in (1,2,17,95,200,257,510,511):
        end=min(512,at+5)
        p2=p[:,:end].clone()
        p2[:,at:]*=1.63
        v,_,anchor=factors(torch.cat([p[:,:end],p2]),5.)
        v.requires_grad_()
        z=m.encoder(v,anchor,at-1)[:,0]
        g,=torch.autograd.grad((z[0]*torch.sin(torch.arange(4096))).sum(),v)
        a['cuts'].append([at,int((z[0]!=z[1]).sum()),float(g[0,at:].abs().max()),float(g[1].abs().max()),float(g[0,:at].norm())])
    print(json.dumps(a),flush=True)
~~~

~~~jsonl
{"seed": 381, "max_rel_l2": 3.684784530832985e-07, "lengths_changed_by_batching": 0, "max_bp_difference": 0.0021796758731646502, "tested_bars": 512, "cuts": [[1, 0, 0.0, 0.0, 8947.7099609375], [2, 0, 0.0, 0.0, 6440.9736328125], [17, 0, 0.0, 0.0, 4538.17431640625], [95, 3930, 0.0, 0.0, 768.9104614257812], [200, 3876, 0.0, 0.0, 1020.334716796875], [257, 3946, 0.0, 0.0, 1169.1829833984375], [510, 3895, 0.0, 0.0, 746.96435546875], [511, 3960, 0.0, 0.0, 744.0491333007812]]}
{"seed": 382, "max_rel_l2": 3.693810981530987e-07, "lengths_changed_by_batching": 0, "max_bp_difference": 0.002176695642196755, "tested_bars": 512, "cuts": [[1, 0, 0.0, 0.0, 4316.59130859375], [2, 0, 0.0, 0.0, 3172.210693359375], [17, 0, 0.0, 0.0, 3715.747314453125], [95, 3876, 0.0, 0.0, 799.0029296875], [200, 3892, 0.0, 0.0, 992.611083984375], [257, 3801, 0.0, 0.0, 1059.247802734375], [510, 3946, 0.0, 0.0, 758.833251953125], [511, 3932, 0.0, 0.0, 754.0756225585938]]}
~~~

## 复现原影线误停，同一槽位改未来

~~~python
import numpy as np,torch,json
from src.net import Model,factors
from src.inference import encode,read
from src.trace import bytes32
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
dev=torch.device('cpu')
def sample():
    gen=torch.Generator().manual_seed(7123)
    op=9000+torch.randint(-10,11,(1,512),generator=gen).cumsum(1).double()
    c=op+torch.randint(-7,8,(1,512),generator=gen)
    return torch.stack((op,torch.maximum(op,c)+1,torch.minimum(op,c)-2,c),2)
p=sample()
from src.trace import trace
for seed in (381,382):
    torch.manual_seed(seed)
    m=Model().eval()
    with torch.no_grad():
        f,_,anchor=factors(p,5.)
        ans={}
        for n in (17,95,200,257,510,511):
            end=min(n+5,512)
            x=p[:,:end].repeat(2,1,1)
            x2=x.clone()
            x2[:,n:]*=1.63
            a=m.encoder(factors(x,5.)[0],anchor.repeat(2),n-1)[:,0]
            b=m.encoder(factors(x2,5.)[0],anchor.repeat(2),n-1)[:,0]
            ans[n]=[int((a[0]!=a[1]).sum()),int((a!=b).sum()),float((a-b).norm()/a.norm())]
        print(seed,ans,flush=True)
        q=p.repeat(7,1,1)
        for j,(i,f0) in enumerate([(i,f0) for i in (0,1,94) for f0 in (1,2)],1):
            q[j,i,f0]+=1 if f0==1 else -1
        x,_,a=factors(q,5.)
        for i in (88,):
            z=m.encoder(x[:,:i+8],a,i)
            print("94",seed,[(j,int((z[0,:6]!=z[j,:6]).sum())) for j in (5,6)],float((z[0,:6]-z[5,:6]).norm()/z[0,:6].norm()))
        try:
            tr=trace(m,p.numpy(),np.ones(1),[[0,0,0,0]],5.,dev,None)
            print("trace complete",seed,flush=True)
        except Exception as e:
            print("trace failed",seed,str(e),flush=True)
~~~

## 完全相同的副本对照

~~~python
import numpy as np,torch,json
from src.net import Model,factors
from src.inference import encode,read
from src.trace import bytes32
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
dev=torch.device('cpu')
def sample():
    gen=torch.Generator().manual_seed(7123)
    op=9000+torch.randint(-10,11,(1,512),generator=gen).cumsum(1).double()
    c=op+torch.randint(-7,8,(1,512),generator=gen)
    return torch.stack((op,torch.maximum(op,c)+1,torch.minimum(op,c)-2,c),2)
p=sample()
from src.trace import trace
for seed in (381,382):
    torch.manual_seed(seed)
    m=Model().eval()
    with torch.no_grad():
        x0=p.repeat(7,1,1)
        q=x0.clone()
        for j,(i0,f0) in enumerate([(i0,f0) for i0 in (0,1,94) for f0 in (1,2)],1):
            q[j,i0,f0]+=1 if f0==1 else -1
        x,_,a=factors(q,5.)
        f=factors(x0,5.)[0]
        combos=[]
        for i in range(0,95,8):
            z=m.encoder(x[:,:i+8],a,i)
            u=m.encoder(f[:,:i+8],a,i)
            for j,cut in ((3,1),(4,1),(5,94),(6,94)):
                n=max(0,min(cut-i,8))
                if n==0:continue
                for k in range(n):
                    if not torch.equal(z[0,k],z[j,k]):
                        combos.append([i+k+1,j,int((z[0,k]!=z[j,k]).sum()),float((z[0,k]-z[j,k]).norm()/z[0,k].norm()),int((u[0,k]!=u[j,k]).sum()),int((u[j,k]!=z[j,k]).sum()),float((z[j,k]-u[j,k]).norm()/z[j,k].norm())])
        print(seed,len(combos),combos[:3],max([v[3] for v in combos]+[0]),max([v[-1] for v in combos]+[0]),flush=True)
~~~

## 区分分项判断和全部读准

原判据的逻辑反例。这里人工指定四个平线参考的分数，给假读数加一个恒定偏差。只验证统计蕴含关系，不能据此推算真模型过线率。

~~~python
from src.evaluate import measure,paired,decide,wick_counts
from src.data import weights
import numpy as np
nwin=648
r=np.arange(nwin)
rows=[[str(i%24),"C",i,i//24] for i in r]
support=dict(full=weights(rows),tick=weights(rows))
report=dict(scores={},interventions={})
q=1000+r[:,None]*.5+np.tile([0.,1.,0.,0.,-1.,0.,1.,1.],64)
q=np.stack((q,q+1,q-1,q),2)
def predict(q):
    y=q.copy()
    y[:,::2,1]+=2.
    return y
for n in (16,64,128,256,512):
 for end in ([False,True] if n<512 else [False]):
    view=str(n)+'-'+str(end)
    part=q[:,-n:] if end else q[:,:n]
    lens=np.full(nwin,n)
    tick=np.ones(nwin)
    y=predict(part)
    m,b,k=measure(part,y,lens,tick)
    _,c,_=measure(part,np.full_like(y,part[:,0,0,None,None]),lens,tick)
    paired0=paired(rows,dict(model=b,norm=c,swap=c,flat=c,zero_step=c))
    report['scores'][view]=dict(model=m,paired=paired0)
    for f,s in [(1,1.),(2,-1.)]:
        # one distinct synthetic window per position; same bias before and after
        ii=np.arange(nwin)%n
        modified=part.copy()
        modified[r,ii,f]+=s
        status=wick_counts(y,np.ones((nwin,1)),predict(modified),np.zeros((nwin,1)),np.ones(nwin,dtype=bool),ii,f,np.full(nwin,s))
        assert np.all(status[:,1]==1)
        # No sampling involved in conditional rate, by translation it's exactly 1 on every row
        from src.evaluate import positions
        pos=positions(n,nwin)[1]
        report['interventions'][view+str(f)]=dict(required=True,min_count=int(np.bincount(pos).min()),worst_rate=1.)
dec=decide(report,support)
print('under known controls',dec['all_views_and_wick'],m['joint'],m['far'],np.sum(k.all(1)),m['turns']['all'])
from src.net import Model
M=Model()
for label,mod in M.named_children():
 print(label,[(k,sum(p.numel() for p in v.parameters())) for k,v in mod.named_children()])
print('proj', (M.encoder.write.weight.numel()+M.encoder.write.bias.numel()+M.decoder.project.weight.numel())/sum(p.numel() for p in M.parameters()))
i=np.arange(1,513);a=i[:,None]-i
w=(a>=0)*(1/i[:,None]+1/(513-i))/(2*512)
for lo,hi in [(0,0),(0,7),(256,511),(448,511),(496,511),(511,511)]:
 print(lo,hi,w[(a>=lo)&(a<=hi)].sum(), int(((a>=lo)&(a<=hi)).sum()))
print('last row mass',w[-1].sum(),'loss ratio',w[a==0].sum()/w[-1,0])
print('tested cells',sum([n for n in [16,64,128,256,512]]),sum([16,64,128,256,512])/131328)
~~~

## 有限表达能力的构造

给定一条人工行情，手设写频率和反向读频率，测试影长为两档与两档之间的差异。这里只是可表达性的特例，注意力残差被置零。输出影长的 softplus 经过两点定标，未拟合中点。第二段另测物理截断与逐行复读。

~~~python
# Synthetic feasibility witness, never an initialization or training candidate.
import torch,numpy as np,math
from src.net import Model, factors
from src.inference import encode,read
from src.trace import bytes32
torch.set_num_threads(3)
torch.manual_seed(9123)
m=Model().eval()
s=5.
n=512
with torch.no_grad():
    for p in m.parameters():p.zero_()
    e,d=m.encoder,m.decoder
    freq=(torch.arange(512,dtype=torch.float64)-256)*(2*math.pi/512)
    e.freq.copy_(freq.repeat(4)); d.freq.copy_(-e.freq)
    for i in range(4):e.up.weight[i,i]=1.
    e.up.bias[4]=1.
    for k,start in enumerate([0,2048,512,2560,1024]):
        e.write.weight[start:start+512,k]=1.
        d.project.weight[k,start:start+512]=4.
    h1,_,h2=d.summary
    h1.weight[:3,4]=1.
    h1.bias[0]=-6.; h1.bias[1]=-12.
    h1.weight[3,-1]=1;h1.weight[4,-1]=-1
    h2.weight[0,0]=1.;h2.weight[0,1]=-1.
    h2.weight[0,3]=1.;h2.weight[0,4]=-1.
    h2.weight[1,2]=1.;h2.bias[1]=-.01
    d.out.weight[0,0]=d.out.weight[1,1]=1.
    for k in (2,3):
        d.out.weight[k,k]=12.+math.log(math.expm1(1.))
        d.out.bias[k]=-12.
    op=torch.rand(1,512,dtype=torch.float64)*4-2.
    op[:,0]=0.
    c=torch.rand(1,512,dtype=torch.float64)*4-2.
    shadows=torch.randint(0,2,(2,1,512)).double()
    for kind in ['binary','half']:
        if kind=='half':shadows.fill_(.5)
        q=torch.stack([op,torch.maximum(op,c)+shadows[0],torch.minimum(op,c)-shadows[1],c],2)
        p=8371*torch.exp(q*s/10000)
        rows=[];counts=valid=correct=0
        for lo in range(0,n,8):
            stop=lo+8
            if kind=='half' and stop!=512:continue
            f,_,o=factors(p[:,:stop],s)
            z=torch.from_numpy(bytes32(m.encoder(f,o,lo)[0]))
            y,k=read(m,z,s)
            for j,h in enumerate(range(lo+1,stop+1)):
                counts+=int(k[j]==h)
                err=torch.abs(torch.log(y[j,:h].flip(0)/p[0,:h]))*1e4
                valid+=h; correct+=int((err.max(1).values<.5).sum())
                rows.append(float(err.max()))
        print(kind,counts,valid,correct,np.nanmax(rows),np.nanmedian(rows))
~~~

~~~python
# Synthetic feasibility witness, never an initialization or training candidate.
import torch,numpy as np,math
from src.net import Model, factors
from src.inference import encode,read
from src.trace import bytes32
torch.set_num_threads(3)
torch.manual_seed(9123)
m=Model().eval()
s=5.
n=512
with torch.no_grad():
    for p in m.parameters():p.zero_()
    e,d=m.encoder,m.decoder
    freq=(torch.arange(512,dtype=torch.float64)-256)*(2*math.pi/512)
    e.freq.copy_(freq.repeat(4)); d.freq.copy_(-e.freq)
    for i in range(4):e.up.weight[i,i]=1.
    e.up.bias[4]=1.
    for k,start in enumerate([0,2048,512,2560,1024]):
        e.write.weight[start:start+512,k]=1.
        d.project.weight[k,start:start+512]=4.
    h1,_,h2=d.summary
    h1.weight[:3,4]=1.
    h1.bias[0]=-6.; h1.bias[1]=-12.
    h1.weight[3,-1]=1;h1.weight[4,-1]=-1
    h2.weight[0,0]=1.;h2.weight[0,1]=-1.
    h2.weight[0,3]=1.;h2.weight[0,4]=-1.
    h2.weight[1,2]=1.;h2.bias[1]=-.01
    d.out.weight[0,0]=d.out.weight[1,1]=1.
    for k in (2,3):
        d.out.weight[k,k]=12.+math.log(math.expm1(1.))
        d.out.bias[k]=-12.
    op=torch.rand(1,512,dtype=torch.float64)*4-2.
    op[:,0]=0.
    c=torch.rand(1,512,dtype=torch.float64)*4-2.
    shadows=torch.randint(0,2,(2,1,512)).double()
    import tempfile
    from pathlib import Path
    from src.prefix import every_prefix,verify_isolated
    from src.evaluate import states,prices
    from src.identity import ROOT
    q=torch.stack([op,torch.maximum(op,c)+shadows[0],torch.minimum(op,c)-shadows[1],c],2)
    p=8371*torch.exp(q*s/10000)
    dev=torch.device("cpu")
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        out=every_prefix(m,p.numpy(),np.ones(1),s,dev,Path(tmp),states,prices)
        print({k:v for k,v in out.items() if not isinstance(v,list)})
        verify_isolated(m,s,dev,Path(tmp)/'isolated.npz')
        print('witness replayed')
~~~
