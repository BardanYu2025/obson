# 独立复核办法

先按[本次说明](../../README.md)配置 W、A、线程和 PYTHONPATH。原始运行与恢复独占创建，不在已有目录重复跑。以下为发布后额外分析，在仓库根目录执行，只读原始快照。与原判分开，不新增训练、读者拟合、挑选或晋升。已存在的复核 JSON 逐值比对。图只在空目标创建。

## 已发布证据、强先验参照、额外读取和注意力分布

~~~bash
.venv/bin/python - "$A" <<'PY'
from pathlib import Path
import sys,math,hashlib
import torch
from src.study import parent,encode,models,write_check,predict,judge,stream,digest
from src.identity import CFG,ROOT,verify,read,sha,emit
from src.scenes import paired,panel
from src.order import masses,scan,fixed
from src.price import avg
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
release=verify()
dest=ROOT/'reports/20261224_cpu'
def emit_checked(name,data):
    if (dest/name).exists():
        assert data==read(dest/name)
    else:
        emit(name,data)
def signed(c,model):
    r=c/(c.square().mean(1,keepdim=True)+1e-6).sqrt()
    w=model.score(r.abs().unsqueeze(2)).squeeze(2).softmax(1)
    if model.ordered: att=masses(w,8)
    else:
        a=w.unsqueeze(2)*fixed(512,w.dtype)
        att=a/a.sum(1,keepdim=True)
    s=(att*r.tanh().unsqueeze(2)).sum(1)
    assert torch.equal(s,model(c)[:,:8])
    return w,att
def complete(h,truth):
    return int((h.sign()==truth).view(-1,4).all(1).sum())
def alternate(c):
    # Extra comparator: exhaustive square-wave least squares with two disjoint intervals.
    # Maximize score in windows ending and starting at each boundary, one per side.
    # Every event has 2w bars, unknown center and amplitude. Ties: first maximum.
    n=len(c)
    p=torch.nn.functional.pad(c.double().cumsum(1),(1,0))
    l,r=[torch.zeros((n,513),dtype=torch.double) for _ in range(2)]
    for w in range(14,29):
        score=(2*p[:,w:-w]-p[:,:-2*w]-p[:,2*w:])/math.sqrt(2*w)
        for t in [l[:,2*w:],r[:,:-2*w]]:
            t.copy_(torch.where(score.abs()>t.abs(),score,t))
    l=l.gather(1,l.abs().cummax(1).indices)
    r=r.flip(1)
    r=r.gather(1,r.abs().cummax(1).indices).flip(1)
    k=(l*l+r*r)[:,28:-27].argmax(1)+28
    return (l*r)[torch.arange(n),k]
def diagnostics(c,raw,m,coef,s,at,widths,marks):
    y=s.prod(1)
    d,h=predict(marks,coef)
    ideal=predict(m(raw),coef)[1]
    w,att=signed(c,m)
    right=at+2*widths
    ix=torch.arange(512)
    mask=(ix>=at[:,:,None])&(ix<right[:,:,None])
    mass=(w[:,None,:]*mask.repeat_interleave(4,0)).sum(2)
    exp=mass.sum(1)
    hit=(h.sign()==y).reshape(-1,4).all(1)
    out=dict(hit=avg(h.sign()==y),correct=int(hit.sum()),
        raw_complete=complete(ideal,y),read_disagree=avg(h.sign()!=ideal.sign()),
        product_complete=complete(d.prod(1),y),
        product_hit=avg(d.prod(1).sign()==y),
        fraction=avg(mask.any(1)),focus=avg(exp),
        weaker_mass=avg(mass.amin(1)),neff=avg(1/(w*w).sum(1)),
        d=avg((h.reshape(-1,4)*y.reshape(-1,4)).mean(1)))
    for cond,key in [(hit,"succeeded"),(~hit,"missed")]:
        if cond.any():
            out[key]=dict(focus=avg(exp.reshape(-1,4)[cond]),
                weaker_mass=avg(mass.amin(1).reshape(-1,4)[cond]),
                width_ratio=avg(widths[cond].amin(1)/widths[cond].amax(1)))
    return out
def collision():
    # Integer CDF masses multiplied by 512**8, no roundoff in proof.
    base=[1]*512
    x=base.copy()
    x[128:384]=[(-1)**i.bit_count() for i in range(256)]
    y=x[:128]+[-u for u in x[128:384]]+x[384:]
    for r in range(1,9):
        def num(i):
            return sum(math.comb(8,k)*i**k*(512-i)**(8-k) for k in range(r,9))
        assert sum((num(i+1)-num(i))*(x[i]-y[i]) for i in range(512))==0
    return sum(a!=b for a,b in zip(x,y))
g=stream(CFG['train'])
exposure=hashlib.sha256()
for _ in range(512):
    for z in paired(g,32): exposure.update(z.numpy().tobytes())
summary=dict(release=release,exposure=exposure.hexdigest(),different=collision(),runs={})
pic={}
for seed in [873,874]:
    model=parent(Path(sys.argv[1]),'J',seed)
    ms=models(seed)
    r=read(dest/f'pair-{seed}.json')
    ck=ROOT/f'runs/pair-{seed}.pt'
    rp=read(dest/f'replay-{seed}.json')
    assert r['release']==rp['release']==release and rp['restored'] and sha(ck)==rp['sha']==r['sha']
    assert digest(model)==r["parent"] and digest(ms['order'])==r['init']
    assert r['history']['exposure']==exposure.hexdigest() and r['checks']==judge(r['stats'])
    st=torch.load(ck,map_location='cpu',weights_only=True)
    for name,m in ms.items():m.load_state_dict(st["ms"][name])
    record=summary['runs'][str(seed)]=dict(price=r['checks']['price_protected'],panels={})
    for name in CFG["panels"]:
        x,s,at,width=panel(stream(CFG[name]),128,name)
        out,pred,drift,z,_=write_check(model,st['w'],ms,x)
        from src.write import decode
        c=decode(z,st['w'])[:,:,3]
        raw=x[:,:,3]
        y=s.prod(1)
        assert (scan(raw.double())>=0).all() and (scan(pred[:,:,3].double())>=-1e-9).all()
        b=record["panels"][name]=dict(
            alternate_raw=complete(alternate(raw),y),
            alternate_decoded=complete(alternate(pred[:,:,3]),y),
            scan_negative_float32=int((scan(pred[:,:,3])<0).sum()),methods={})
        # First four versions of the first draw for inspection, no selection.
        scene=pic.setdefault(name,dict(raw=raw[:4].tolist(),ref=s[:4].tolist(),at=at[0].tolist(),width=width[0].tolist(),seeds={}))
        ex=scene["seeds"][str(seed)]=dict(pred=pred[:4,:,3].tolist(),methods={})
        for k in ms:
            m=ms[k]
            coef=st["coefs"][k]
            metrics=diagnostics(c,raw,m,coef,s,at,width,out[k])
            assert metrics["correct"]==r["stats"][name]["methods"][k]["complete"]
            b["methods"][k]=metrics
            if k in ('order','clock','shared_order','shared_clock'):
                w,att=signed(c[:4],m)
                d,h=predict(out[k][:4],coef)
                ex['methods'][k]=dict(weight=w.tolist(),slots=(att*torch.arange(1,513)[None,:,None]).sum(1).tolist(),
                    signed=out[k][:4,:8].tolist(),d=d.tolist(),h=h.tolist())
        for key in ['order','shared_order','initial']:
            print(seed,name,key,{k:round(v,4) for k,v in b["methods"][key].items() if not isinstance(v,dict)})
        print("extra matched arithmetic",b['alternate_raw'],b['alternate_decoded'])
emit_checked('crosscheck.json',summary)
import json
p=ROOT/'runs/first-chart.json'
if not p.exists():p.write_text(json.dumps(pic))
else:assert read(p)==pic
import itertools
# Same target, independent brute force on short artificial windows.
# Pad vectors to preserve the declared 512 length; enumerate all two-event cuts.
for kind in ["random","tie_free"]:
    g=stream(120121)
    c=torch.randn(2,512,generator=g,dtype=torch.double)
    if kind=="tie_free": c[:,25:70]*=20
    result=alternate(c)
    p=torch.nn.functional.pad(c.cumsum(1),(1,0))
    events=[]
    for w in range(14,29):
        for t in range(513-2*w):
            s=(2*p[:,t+w]-p[:,t]-p[:,t+2*w])/math.sqrt(2*w)
            events.append((t,t+2*w,s))
    import numpy as np
    a,b,v=zip(*events)
    a=np.array(a)
    b=np.array(b)
    t=torch.stack(v).numpy()
    for col in range(2):
        energy=t[:,col]**2
        best=-1.
        for i in range(0,len(a),128):
            mat=energy[i:i+128,None]+energy[None]
            mat[b[i:i+128,None]>a[None]]=-1
            x,y=np.unravel_index(mat.argmax(),mat.shape)
            if mat[x,y]>best:
                best=mat[x,y]
                expected=t[i+x,col]*t[y,col]
        assert math.isclose(expected,result[col].item(),abs_tol=1.e-9)
print("complete matched-template enumeration passed")
PY
~~~

## 条件相关分解与冻结权重互换

256 组独立几何，每组 16 个背景，分两批分别计均值与方向系数。截距方差用两批之间中心化的协方差，方向系数平方用跨批乘积。有限样本估计值可有微小负数。分母为全体分数方差，故比值有有限样本误差。与训练的批内稳定化相关分开。

~~~bash
.venv/bin/python - <<'PY'
import torch, math, json
from src.identity import ROOT, emit, read, sha, verify
from src.study import models
from src.scenes import stream, spec, background, wave
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.use_deterministic_algorithms(True)
dest=ROOT/'reports/20261224_cpu'
res=dict(release=verify(),source="new synthetic ordinary price inputs, no calibration or parent",arms={},cross={})
ms={}
for i in [873,874]:
    batch=models(i)
    ck=ROOT/f'runs/pair-{i}.pt'
    assert read(dest/f'pair-{i}.json')["sha"]==sha(ck)
    st=torch.load(ck,weights_only=True,map_location="cpu")
    for key in ["order","shared_order","initial","clock"]:
        q=batch[key]
        q.load_state_dict(st["ms"][key])
        ms[f"{i}_{key}"]=q
# 256 geometry draws, two independent banks of 8 backgrounds apiece.
# Both directions are fully crossed for each bank and each background.
g=stream(211001)
geometry=spec(g,256)
s=torch.tensor([[-1,-1],[-1,1],[1,-1],[1,1]])
target=s.prod(1).double()
def draw():
    geom=tuple(t.repeat_interleave(16,0) for t in geometry)
    return wave(s.expand(4096,-1,-1),geom,background(g,4096))[0]
c=draw()
keys=['873_order','874_order','873_shared_order','874_shared_order']
def decompose(h):
    f=h.double().view(256,2,8,4)
    v=f.var(unbiased=False).item()
    p=f.mean(2)
    a=p.mean(2)
    b=(p*target).mean(2)
    # Independent banks within G. Centered covariance of conditional intercepts.
    cov=((a[:,0]-a[:,0].mean())*(a[:,1]-a[:,1].mean())).sum().item()/255
    repeat=(b[:,0]*b[:,1]).mean().item()
    corr2=b.mean().item()**2/v
    return dict(squared_correlation_with_relation=corr2, value_variance=v,
        independent_expected=.75*corr2,shared_intercept=cov/v,
        shared_interaction=.75*repeat/v,shared_expected=(cov+.75*repeat)/v)
for k,m in ms.items():
    z=torch.cat([m(part) for part in c.split(128)])
    res['arms'][k]=decompose(z[:,8])
    if k in keys:
        res['cross'][k]={}
        for t in keys:
            model=ms[t]
            i,j=model.ij
            h=((z[:,i]*z[:,j])*model.mix).sum(1)
            if k==t: assert torch.equal(h,z[:,8])
            res['cross'][k][t]=decompose(h)["squared_correlation_with_relation"]
print(json.dumps(res,indent=2))
if not (dest/'attribution.json').exists():emit('attribution.json',res)
else:assert read(dest/'attribution.json')==res
PY
~~~

## 生成交互核对和检查可切换内容

~~~bash
.venv/bin/python - <<'PY'
from src.identity import ROOT,read
import json
d=ROOT/'reports/20261224_cpu'
def clean(t):
    if isinstance(t,dict):return {k:clean(v) for k,v in t.items() if k!='signed'}
    if isinstance(t,list):return [clean(v) for v in t]
    if isinstance(t,float):return round(t,8)
    return t
z=clean(read(ROOT/'runs/first-chart.json'))
scores={str(i):{key:{k:v['complete'] for k,v in read(d/f'pair-{i}.json')['stats'][key]['methods'].items()} for key in z} for i in (873,874)}
out="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一段价格，两次波动，三种判断</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:26px 26px 52px;background:#f5f6f3;color:#1d353a;font:16px/1.6 system-ui,"PingFang SC",sans-serif}
small,label,p{color:#4e6569}h1{font-size:clamp(22px,4vw,33px);margin:4px 0 2px;letter-spacing:-.04em}h2{font-size:18px;font-weight:650;margin:0}
p{margin:5px 0 12px}section{background:white;border:1px solid #d8e2e2;border-radius:13px;margin:10px 0;padding:15px 19px}main section{border-left:5px solid var(--ink)}header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
nav{justify-content:flex-start;gap:15px}select{border:1px solid #b3c6c6;font:inherit;display:block;background:#fff;border-radius:7px;padding:5px 10px;color:#092d36}svg{width:100%;display:block;overflow:visible}text{font:13px system-ui;fill:#4d666b}.metrics{display:flex;flex-wrap:wrap;gap:10px 22px;font-size:15px}b{font-variant-numeric:tabular-nums}strong{color:#006758}em{color:#b4452e;font-style:normal}a{color:#006758}#title{font-weight:650}
@media(max-width:650px){body{padding:14px 9px}section{padding:12px}text{font-size:20px}h2{font-size:16px}.metrics{font-size:14px}}
</style>
<header><small>BABEL　/　2026.12.24　/　人工行情 · 本地验证</small><small>每组首个底稿，固定展示</small></header>
<h1>价格读得准，模型看对地方了吗？</h1>
<p>两次波动各自可以先高后低，也可以先低后高。切换方向，看模型能否跟着改判。浅黄色区域只用来核对，模型没有收到这些边界。</p>
<nav>
<label>行情<select id="scene"><option value="check">普通方波</option><option value="move">都移到前半窗</option><option value="shape">同位置改成三角形</option></select></label>
<label>第一段<select id="a"><option>先低后高</option><option>先高后低</option></select></label>
<label>第二段<select id="b"><option>先低后高</option><option selected>先高后低</option></select></label>
<label>注意力<select id="mode"><option value="order">按关注顺序</option><option value="clock">按栏序位置</option></select></label></nav>
<section><div class="row"><h2 id="title"></h2><span><b style="color:#334849">实线为真实人工价格</b>　<b style="color:#c65826">虚线为 874 读回</b></span></div>
<div id="price"></div><small id="err"></small></section>
<p>下方是写入时对每根价格分配的注意力。三图共用纵轴。圆点为八次关注各自的期望位置，重叠时会靠在一起。注意力不等于因果贡献。</p>
<main id="out"></main>
<small>四问全对统计覆盖 128 个不同底稿。每份向量独立读取。两段方向分别由八个有正负的数判断，关系由另一个组合分数判断。为方便展示只画收盘。图中的标签、判定和权重都来自末步模型。</small>
<script id="values" type="application/json">@@</script>
<script>
const [data,all]=JSON.parse(document.getElementById('values').textContent), el=id=>document.getElementById(id)
const X=t=>36+t*916/511
function draw(){
 const id=el('scene').value, o=data[id], j=2*el('a').selectedIndex+el('b').selectedIndex, choice=el('mode').value, p=o.raw[j], truth=o.ref[j][0]*o.ref[j][1]
 const mark=(v,label)=>v?'<strong>'+label+'</strong>':'<em>'+label+'</em>'
 const rect=(h)=>o.at.map((v,i)=>'<rect x="'+X(v)+'" width="'+(X(v+2*o.width[i])-X(v))+'" height="'+h+'" fill="#fdf0c5"/>').join('')
 const svg=(h,body)=>'<svg viewBox="0 0 980 '+h+'" role="img">'+body+'</svg>'
 const path=(z,f,color,more='')=>'<polyline points="'+z.map((v,i)=>X(i)+','+f(v)).join(' ')+'" stroke="'+color+'" stroke-width="1.8" fill="none" '+more+' />'
 const row=i=>o.seeds[i].pred[j], maxerr=i=>Math.max(...p.map((x,t)=>Math.abs(x-row(i)[t]))).toFixed(4)
 const y=x=>90-x*10
 el('title').textContent='第 1 至 512 根　·　实际'+(truth>0?'顺序相同':'顺序相反')
 el('price').innerHTML=svg(211,rect(180)+'<path d="M36 90 H952" stroke="#93a7ae"/>'+[-8,0,8].map(v=>'<text x="6" y="'+(y(v)+5)+'">'+v+'</text>').join('')+path(p,y,'#334849')+path(row(874),y,'#d35a23','stroke-dasharray="5 5"')+[1,128,256,384,512].map(v=>'<text x="'+X(v-1)+'" y="202" text-anchor="middle">'+v+'</text>').join(''))
 el('err').textContent='最大收盘误差　873 为 '+maxerr(873)+'，874 为 '+maxerr(874)+' 个模拟价格单位。虚线与实线接近重合。'
 const items=[[873,choice,'#47629c','873 · 独立幅度和时长'],[874,choice,'#007a6c','874 · 独立幅度和时长'],[874,'shared_'+choice,'#ae5d2f','874 · 配对时共享幅度和时长']]
 const lookup=(i,k)=>o.seeds[i].methods[k]
 const top=Math.max(...items.map(([i,k])=>Math.max(...lookup(i,k).weight[j])))
 el('out').innerHTML=items.map(([i,k,color,title])=>{
 let t=lookup(i,k), v=t.weight[j],mass=v.reduce((a,x,r)=>a+(o.at.some((z,q)=>r>=z&&r<z+2*o.width[q])?x:0),0)
 let D=t.d[j],h=t.h[j]
 return '<section style="--ink:'+color+'"><div class="row"><h2>'+title+'</h2><b>'+mark(h*truth>0,(h>0?'判相同':h<0?'判相反':'未判定')+(h*truth>0?'　✓':'　×'))+'</b></div>'+svg(94,rect(88)+path(v,x=>69-64*x/top,color)+t.slots[j].map(t=>'<circle cx="'+X(t-1)+'" cy="81" r="5" fill="'+color+'"/>').join(''))+
 '<div class="metrics"><span>两段合计注意力 <b>'+(mass*100).toFixed(1)+'%</b></span>'+D.map((v,r)=>'<span>第'+(r+1)+'段 '+mark(v*o.ref[j][r]>0,v>0?'先高后低':'先低后高')+'</span>').join('')+'<span>四问全对 <b>'+all[i][id][k]+' / 128 组</b></span></div></section>'
 }).join('')
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw)
draw()
</script></html>"""
assert (d/'evidence.html').read_text()==out.replace('@@',json.dumps([z,scores],separators=(',',':')))
PY
node - "$W/reports/20261224_cpu/evidence.html" <<'JS'
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const s=fs.readFileSync(process.argv[2],'utf8'),code=s.split('<script>')[1].split('</script>')[0]
const targets={values:{textContent:s.split('type="application/json">')[1].split('</script>')[0]},a:{selectedIndex:0},b:{selectedIndex:1},scene:{value:"check"},mode:{value:"order"},title:{},err:{},out:{},price:{}}
const cx=vm.createContext({document:{getElementById:i=>targets[i],querySelectorAll:s=>[targets.a,targets.b,targets.mode,targets.scene]}})
vm.runInContext(code,cx)
let n=0
for(const scene of ['check','move','shape'])for(const a of [0,1])for(const b of [0,1])for(const mode of ['clock','order']){
 targets.a.selectedIndex=a; targets.b.selectedIndex=b;targets.mode.value=mode;targets.scene.value=scene;targets.scene.onchange();
 assert.equal((targets.out.innerHTML.match(/<section/g)||[]).length,3)
 assert.equal((targets.out.innerHTML.match(/<circle/g)||[]).length,24)
 assert(!/undefined|NaN|Infinity/.test(targets.out.innerHTML+targets.price.innerHTML))
 assert(targets.title.textContent.endsWith(a===b?'相同':'相反')); n++
}
console.log('Rendered cases, simulated DOM',n)
JS
~~~
