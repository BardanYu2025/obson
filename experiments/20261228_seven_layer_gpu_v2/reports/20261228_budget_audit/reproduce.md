# 上机审计的本地复算

仅在仓库根执行下列命令。前三段为人工数据，最后一段为封存训练输入的地址计算。代码只在本次 Python 进程里临时指定人工试验的观测步，不写入发布配置，不加载市场模型。复算数字见 [原始记录](execution.json)。

```bash
W=experiments/20261228_seven_layer_gpu_v2
P=.venv/bin/python
export PYTHONPATH="$PWD/$W" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$P" -B -m pytest -q -p no:cacheprovider "$W/tests"
```

## 复制同一份样本

```bash
"$P" -B - <<'PY'
import torch,json
from src import readers
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def case(seed):
    g=torch.Generator().manual_seed(seed)
    def draw(n):
        x=torch.randn(n,8,generator=g)/(8**.5)
        v=x[:,0].sign()*x[:,1].sign()
        y=torch.stack([(v<0).float(),torch.zeros(n),(v>0).float(),v,1+v],1)
        return x,y
    x,y=draw(1536)
    a,b=draw(1178)
    q,t=draw(4096)
    out=[]
    for repeat in [1,16,192]:
        fit=readers.fit(x.repeat(repeat,1),y.repeat(repeat,1),a,b,1)
        m=fit[-1]
        pred,_=readers.predict(fit,q)
        details = {k:dict(selected_epoch=int(m['selected'][k][0]),independent_brier=readers.score(p,t).mean(0)[0].item()) for k,p in pred.items()}
        out.append(dict(seed=seed,distinct=len(x),copies=repeat,steps=m['curve'][-1]['updates'],calibration_32=m['same_updates']['32']['mlp'][0],**details))
    return out
print(json.dumps([case(seed) for seed in (872,873,874)],indent=2))
PY
```

## 交叉固定训练步与数据量

```bash
"$P" -B - <<'PY'
import json
import torch
from src import readers
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def one(seed):
    g = torch.Generator().manual_seed(seed)
    def draw(n):
        x = torch.randn(n,8,generator=g)/(8**.5)
        v=x[:,0].sign()*x[:,1].sign()
        y=torch.stack([(v<0).float(),torch.zeros(n),(v>0).float(),v,1+v],1)
        return x,y
    x,y=draw(1536)
    a,b=draw(1178)
    q,t=draw(4096)
    ext,labels=draw(24576-len(x))
    out=[]
    for n,xx,yy,marks in [(1536,x,y,[16,256]), (24576,torch.cat((x,ext)),torch.cat((y,labels)),[1,16])]:
        old = readers.DESIGN["marks"]
        try:
            readers.DESIGN["marks"]=marks
            models,paths,base,unit,run=readers.fit(xx,yy,a,b,1)
        finally:
            readers.DESIGN["marks"]=old
        for info in run['curve']:
            e=info['epoch']
            row=dict(seed=seed,distinct=n,steps=info['updates'],examples=n*e,epoch=e)
            assert row["examples"] == row["steps"]*512
            for m,k in zip(models,('linear','mlp'),strict=True):
                m.load_state_dict(paths[k,e])
                row[k]=float(readers.error(m,q,t,base,unit)[0])
            out.append(row)
    return out
print(json.dumps([one(seed) for seed in (872,873,874)],indent=2))
PY
```

## 数实际使用的历史 K 线

```bash
T=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-inputs
TICKS=experiments/20261227_frozen_price_diagnosis_v1/runs/unpack/20261227_frozen_price_diagnosis_v1/delivery-ticks.json
"$P" -B "$W/scripts/support.py" "$T" "$TICKS"
"$P" -B - "$T" "$TICKS" <<'PY'
import json,sys,numpy as np
from src.tape import Panel
from src import ladder
from src.horizon import H
from src.identity import read, release, revision
import pathlib
print(release(),revision(),file=sys.stderr)
panel=Panel(pathlib.Path(sys.argv[1]),read(sys.argv[2]))
ladder.qualify(panel)
result={}
for h in H:
    result[h]={}
    for s in ladder.SIZES:
        z=panel.bank.fit[s][h]
        i=panel.bank.ids[z]
        gaps=np.diff(i)
        n=len(i)
        result[h][s]=dict(n=n,input_bars=int(512+np.minimum(gaps,512).sum()),touches=int(n*512),shared_with_previous=int((gaps<512).sum()),last_batch=n%512,blocks=len(set(panel.bank.clock[z,1]//(1440*28))),products=len({panel.bank.rows[k][0] for k in z}))
        # Independently mark the exact union by a sweep over all sealed addresses.
        edge=np.zeros(len(panel.tape)+1,dtype=np.int8)
        edge[i]+=1
        edge[i+512]-=1
        np.cumsum(edge,dtype=np.int8,out=edge)
        assert edge.min()>=0 and edge.max()<=8
        assert np.count_nonzero(edge)==result[h][s]["input_bars"]
        assert np.all(gaps>h)
print(json.dumps(result,indent=2))
PY
```
