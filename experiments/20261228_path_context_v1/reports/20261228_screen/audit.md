# 事后分析与复算

只用于判断人工换题有多难、为真实验证盘点题量。不补写冻结判据、不训练第二次、不新增可执行入口。所有行情均在价格模型训练区。此前已经检查过这段行情，未来开发和独立留出分开。

## 实际市场有没有能要求切换背景的题

在末 96、192、384 根各切 16 格。每个早格最高和每个晚格的高低范围交叉比较，边界相等单列。对任意两行，先找只有第一行落入的列，再找只有第二行落入的列。两类列数相乘即该行对的交叉题数。这与枚举两行两列逐一检查一致。只需一组存在就把该窗口计入覆盖。每个窗口内的多题先平均。本次选题全部在生成标准答案一侧完成。

|末段长度|有交叉题的自然母窗|其中八品种母窗|八品种有效时间块|八品种只用开收重算，四项全对|用早格均价替代早格最高，四项全对|
|---|---:|---:|---:|---:|---:|
|96|18,268|2,814|71.23|36.85%|10.51%|
|192|19,393|2,887|72.38|48.41%|10.07%|
|384|20,240|2,889|73.19|58.77%|10.71%|

最后一列仍用真实晚格范围，只替换历史统计。两项都允许直接看原价，说明难度随尺度变化，尤其长档只看实体已有一定可行性。不能将训练区题量当成开发区数量。真实判定须预检独立核对。拟写入的 31 个品种共 33,944 窗。以北京时间 2021 年 1 月 1 日为界，末时刻早于边界 24,012 窗，首时刻不早于边界 9,901 窗。余下 31 窗跨界不使用。

## 为什么原样有时比交互差

以所有人工样本拼接的向量为对象。原样误差 e，交互误差 j，标准原样 y，标准交互 J。两种归一平方误差各有自己的分母。先将交互误差换到同一单位，反三角不等式给出

$$
\|e-j\|/\|y\| \ge \max(0,\sqrt{r_{原样}}-\sqrt{r_{交互}\|J\|^2/\|y\|^2}).
$$

这个下界包含不随反射改变的误差和只随一侧改变的误差，不能定位是哪一层出了错。人工报价取同一批计分生成器，复核四种标签数量相同。均价规则用首格与末格各自后两根均价减前两根均价，两个差的乘积为正就回答同向。数值上可以只靠原始行情算出，不应从人工换题增益推断真实市场已能迁移。

## 复算片段

在仓库根目录，以锁定解释器执行。各段独立，输入路径为本实验目录和相同的训练区清单目录。不会读取权重。

### 人工换题

```bash
.venv/bin/python - experiments/20261228_path_context_v1 experiments/20261224_price_geometry_gpu_v1/runs/offline/test-inputs <<'PY'
from pathlib import Path
import sys,json,torch,numpy as np
root=Path(sys.argv[1])
sys.path.insert(0,str(root/"src"))
import toy
torch.set_num_threads(1)
report=root/"reports/20261228_screen"
result=json.loads((report/"toy.json").read_text())
assert toy.seal()==result["release"]
out=[]
for packet in result["experiments"]:
    seed=packet["seed"]
    x=toy.generate(2048,torch.Generator().manual_seed(seed+300))
    y=toy.change_labels(x)
    assert np.bincount(y).tolist()==packet['labels'][1]
    tables=torch.cat([toy.teacher(toy.four(p)) for p in x.split(128)])
    base=tables[:,0].double()
    mix=toy.mix(tables).double()
    ratio=(mix.square().sum((0,2))/base.square().sum((0,2))).numpy()
    row=packet['tests']['pair']
    L=np.sqrt(row['natural_nse'])
    J=np.sqrt(ratio*row['mixed_nse'])
    def hit(scores):
        h=(scores.sign().numpy()==np.where((y==0)|(y==3),1.,-1.))
        cell=[float(h[y==k].mean()) for k in range(4)]
        return dict(macro=float(np.mean(cell)),cell=cell)
    avg=x.double().mean(-1).reshape(-1,16,4)
    direction=avg[:,:,2:].mean(-1)-avg[:,:,:2].mean(-1)
    out.append(dict(seed=seed,interaction_fraction=ratio.tolist(),natural_error_norm=L.tolist(),
        interaction_error_norm=J.tolist(),other_component_lower_norm=np.maximum(0,L-J).tolist(),
        signed_first_last_entry=hit(base[:,0,7]),half_mean_control=hit(direction[:,0]*direction[:,-1]),
        cells=np.bincount(y).tolist()))
print(json.dumps(dict(release=toy.seal(),post_hoc=True,rows=out),indent=2))
PY
```

### 交叉母窗计数

```bash
.venv/bin/python - experiments/20261228_path_context_v1 experiments/20261224_price_geometry_gpu_v1/runs/offline/test-inputs <<'PY'
import numpy as np
from pathlib import Path
import sys,json
root,source=map(Path,sys.argv[1:])
sys.path.insert(0,str(root/'src'))
import support as s
digest=s.seal()
rows,hold=s.windows(source)
tape=np.memmap(source/'bars.i8',mode='r',dtype='<i8').reshape(-1,5)
products=np.array([p for p,c,i in rows])
reserved=np.isin(products,hold)
starts=np.array([i for p,c,i in rows])
time=tape[starts+511,0]
assert time.max()<int(np.datetime64('2022-10-01','m').astype(int))
def panel(q,n):
    p=q[:,-n:].reshape(len(q),16,-1,4)
    a=p[:,:8,:,1].max(2)
    l=p[:,8:,:,2].min(2)
    h=p[:,8:,:,1].max(2)
    inside=((l[:,None,:]<a[:,:,None])&(a[:,:,None]<h[:,None,:])).astype(np.int64)
    outside=((l[:,None,:]>a[:,:,None])|(a[:,:,None]>h[:,None,:])).astype(np.int64)
    flip=inside@outside.transpose(0,2,1)
    count=(flip*flip.transpose(0,2,1)).sum((1,2))//2
    center=p.mean((2,3))
    left=center[:,:8,None]
    def hits(test):
        term=(inside*test)@(outside*(~test)).transpose(0,2,1)
        return (term*term.transpose(0,2,1)).sum((1,2))//2
    # Same membership using only the open and close of each bar.
    o=p[:,:,:,::3]
    ah=o[:,:8].max((2,3))[:,:,None]
    bl=o[:,8:].min((2,3))[:,None,:]
    bh=o[:,8:].max((2,3))[:,None,:]
    body=hits((ah>bl)&(ah<bh))
    price_level=hits((left>l[:,None,:])&(left<h[:,None,:]))
    # Independent enumeration on one window, no use of the model or ranks.
    if (count>0).any():
        t=np.argmax(count)
        r,c=np.triu_indices(8,1)
        v=inside[t]-outside[t]
        diag=(v[r,None]==1)&(v[c,None]==-1)
        off=(v[r,None]==-1)&(v[c,None]==1)
        assert int((diag.sum(-1)*off.sum(-1)).sum())==count[t]
    assert (body<=count).all() and (price_level<=count).all()
    return np.column_stack([count,body,price_level])
stats={}
for n in (96,192,384):
    scores=np.concatenate([panel(tape[b[:,None]+np.arange(512),1:],n) for b in np.array_split(starts,80)])
    stats[n]={}
    for key,ok in [('all',np.ones_like(reserved)),('writer',~reserved),('excluded',reserved)]:
        active=ok&(scores[:,0]>0)
        counts=s.support(active,products,time//s.BLOCK)
        hits=scores[active]
        stats[n][key]=dict(**counts,boards=int(hits[:,0].sum()),by_window_open_close=float((hits[:,1]/hits[:,0]).mean()),by_window_early_mean=float((hits[:,2]/hits[:,0]).mean()))
print(json.dumps(dict(release=digest,post_hoc=True,excluded_for_writer=hold,spans=stats),indent=2))
PY
```

### 示例选取

```bash
.venv/bin/python - experiments/20261228_path_context_v1 experiments/20261224_price_geometry_gpu_v1/runs/offline/test-inputs <<'PY'
from pathlib import Path
import sys,json,itertools
import numpy as np
root,source=map(Path,sys.argv[1:])
sys.path.insert(0,str(root/'src'))
import support as s
rows,hold=s.windows(source)
tape=np.memmap(source/'bars.i8',mode='r',dtype='<i8').reshape(-1,5)
for symbol,contract,i in sorted(rows,key=lambda x:(tape[x[2]+511,0],x)):
    if symbol in hold:continue
    q=tape[i:i+512,1:]
    seq=[int(s.facts(q[None,-n:])[0][0]) for n in [64,512]]
    if seq[0]*seq[1]!=-1:continue
    pp=q[-96:].reshape(16,6,4)
    hi=pp[:,:,1].max(1)
    lo=pp[:,:,2].min(1)
    def score(a,b):return 1 if lo[b]<hi[a]<hi[b] else -1 if hi[a]<lo[b] or hi[a]>hi[b] else 0
    combo=next(((a,b,c,d) for (a,b),(c,d) in itertools.product(itertools.combinations(range(8),2),itertools.combinations(range(8,16),2)) if score(a,c)*score(a,d)==-1 and score(a,c)==score(b,d) and score(a,d)==score(b,c)),None)
    if combo:break
assert combo and i>=0
a,b,c,d=combo
rel=lambda z:1e4*np.log(z/q[-96,0])
ev=dict(symbol=symbol,contract=contract,index=i,end_minute=int(tape[i+511,0]),orders_short_full=seq,blocks0=combo,early_hi=rel(hi[[a,b]]).tolist(),late_low=rel(lo[[c,d]]).tolist(),late_high=rel(hi[[c,d]]).tolist(),grid=[[score(u,v) for v in (c,d)] for u in (a,b)])
print(json.dumps(ev,ensure_ascii=False,indent=2))
PY
```
