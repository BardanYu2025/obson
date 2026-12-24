# 交叉检查和事后定位

[主流程](../../README.md)须使用首次发布的版本，已有运行文件采用独占创建。下方只读取人工快照和结果，不继续训练。分块复算以出现次数加权，保持四反转同组。额外长度和幅度、读者分数分解、随机行代数检查在看到结果后加入。它们不参与原判。

~~~bash
set -e
Z=experiments/20261224_context_update_v1
export A=experiments/20261224_mirror_roll_v1/runs/mirror-roll-cpu.tar.gz
export PYTHONPATH="$PWD/$Z" PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from src.identity import CFG,ROOT,verify,sha,read,emit
from src.data import stream,scenes
from src.update import body
from src.study import digest
from src.update import Writer
release=verify()
folder=ROOT/'reports'/'20261224_cpu'
meta=read(ROOT/'experiment.json')
for source in ['adapted','copied']:
    for item in meta['predecessor'][source]:
        assert sha(item['path'])==item['sha256']
x,v,m,t=scenes(stream(CFG['train']),CFG['bank'],128,'train')
assert torch.equal(body(x).masked_fill(m,0),body(v))
tape=hashlib.sha256(b''.join(a.numpy().tobytes() for a in (x,v,m))).hexdigest()
draw=stream(CFG['draw'])
epoch=CFG['bank']//CFG['batch']
order=torch.stack([torch.randperm(CFG['bank'],generator=draw) for _ in range(CFG['steps']//epoch)])
assert torch.equal(order.sort(1).values,torch.arange(CFG['bank']).expand_as(order))
fingerprint=hashlib.sha256(order.numpy().tobytes()).hexdigest()
out=dict(release=release,tape=tape,order=fingerprint,epochs=len(order),results={})
for seed in CFG['seeds']:
    pair=read(folder/f'pair-{seed}.json')
    replay=read(folder/f'replay-{seed}.json')
    assert replay['restored'] and replay['release']==pair['release']==release
    assert replay['sha']==pair['sha']==sha(ROOT/'runs'/f'update-{seed}.pt')
    assert pair['history']['order']==fingerprint and pair['tape']==tape
    assert len(pair['history']['history'])==len(order)
    for k in CFG['methods']:
        torch.manual_seed(seed)
        assert digest(Writer(k))==pair['init']
    panels={}
    for key in ['check','long','change','null']:
        p=pair['stats'][key]
        shape=(CFG['resamples'],CFG['examples'])
        ids=torch.randint(shape[1],shape,generator=stream(CFG['resample_seed'])).numpy()
        multi=np.stack([np.bincount(h,minlength=shape[1]) for h in ids])
        for k,r in p['paired'].items():
            for col in ['skill','groups','split']:
                target=p['methods'][k]['split_groups' if col=='split' else col]
                reduce=np.mean if col=='skill' else np.sum
                np.testing.assert_allclose(reduce(r[col]),target,atol=1e-12,rtol=0)
        for name,c in p['comparisons'].items():
            a,b=name.rsplit('_',1)
            for field,cell in c.items():
                diff=np.array(p['paired'][a][field],dtype=float)-np.array(p['paired'][b][field],dtype=float)
                np.testing.assert_allclose(diff.mean(),cell['mean'],atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.quantile(multi@diff/shape[1],[.025,.975]),cell['interval'],atol=1e-12,rtol=0)
        panels[key]=dict(initial=p['initial_temp'],initial_split=p['initial_temp_split'],arithmetic=p['arithmetic'],
            reconstructed={k:r['decoded_arithmetic'] for k,r in p['methods'].items()})
    out['results'][str(seed)]=dict(checks=pair['checks'],panels=panels)
out['gate_both']=all(r['checks']['extra_gate'] for r in out['results'].values())
if (folder/'crosscheck.json').exists():assert read(folder/'crosscheck.json')==out
else:emit('crosscheck.json',out)
print('paired checks, initialization, source and exposure matched. Cross selected =',out['gate_both'])
PY
for seed in 873 874; do
 SEED=$seed .venv/bin/python - <<'PY'
import os
from pathlib import Path
import torch
from src.identity import ROOT,read,sha,verify,CFG,emit
from src.study import parent,digest
from src.data import stream,scenes,build,hide
from src.readout import decode
from src.update import body,Writer
from src.check import state,estimate,skill,summary,group,temporary,encode
from src.price import avg,wicks
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
seed=int(os.environ["SEED"])
p=ROOT/'reports/20261224_cpu'
r=read(p/f'pair-{seed}.json')
ck=ROOT/'runs'/f'update-{seed}.pt'
assert sha(ck)==r['sha']
c=torch.load(ck,weights_only=True,map_location="cpu")
assert verify()==c["release"]==r['release']
model=parent(Path(os.environ['A']),'J',seed)
assert digest(model)==c["parent"]
w,coefs=c["w"],c["coefs"]
ms={k:Writer(k).eval() for k in ['ordinary','cross']}
for k,m in ms.items():m.load_state_dict(c['ms'][k])
def make():
    b=CFG['examples']
    x,rm,mask,t=scenes(stream(CFG['check']),b,128,'check')
    # Assign a random magnitude to each opposed pair. Recover the original pairing
    # from the published generator, keeping directions, order, tails and mask fixed.
    g=stream(CFG['check'])
    torch.randint(2,(b,2,16),generator=g)
    torch.randint(8,(b,2,16),generator=g)
    perm=torch.rand(b,2,32,generator=g).argsort(-1)
    amp=torch.randint(1,4,(b,2,16),generator=stream(132900))
    amp=amp.repeat(1,1,2).gather(2,perm).reshape(b,-1).repeat(1,2).repeat_interleave(4,0)
    def tile(v,k):
        z=v.unflatten(1,(4,32))
        return z.repeat(1,1,k,*([1]*(v.ndim-2))).flatten(1,2)
    for repeat in (1,4):
        for varying in (False,True):
            a=tile(body(x)*amp if varying else body(x),repeat)
            s=tile(wicks(x),repeat)
            h=tile(mask,repeat)
            full,limited=build(a,s),hide(a,s,h)
            assert (body(limited).unflatten(1,(4,-1)).sum(2)==0).all()
            assert (body(full).unflatten(1,(4,-1)).sum(2)==0).all()
            if repeat==1 and not varying:
                assert torch.equal(full,x) and torch.equal(limited,rm)
            yield str(128*repeat)+('_vary' if varying else '_one'),full,limited,h,t
def diag(s,t):
    v=s.reshape(-1,4)
    d=(v*t.reshape(-1,4)).mean(1)
    return dict(groups=int(group(s,t).sum()),double_difference_positive=int((d>0).sum()),bias=float(v.mean(1).median()),median_interaction=float(d.median()))
out=dict(release=c['release'],seed=seed,panels={})
with torch.no_grad():
    for tag,x,rm,mask,t in make():
        z,zm=encode(model,x),encode(model,rm)
        no=torch.zeros_like(mask)
        a,b=body(x).chunk(2,1)
        odd=(a*b*t[:,None]<0).repeat(1,2)
        peers={}
        for k,m in {**ms,'prior':None}.items():
            saved=state(m,z,no,w)
            q=decode(saved,w)
            truth=body(x)
            pred=estimate(m,w,zm,mask)
            sch=skill(pred,truth,mask)
            e=body(q)-truth
            xx=diag(summary(saved)@coefs[k],t)
            if m:xx['temp']=diag(temporary(m,z,w)@coefs[k+'_temp'],t)
            xx.update(skill=avg(sch),four=avg((q-x).abs().amax(2)<.5),
                exceptions=avg(e[odd].abs()<.5),other=avg(e[~odd].abs()<.5),
                wrong_way=avg(((e*truth)<0)[odd] & (e[odd].abs()>=.5)),
                flipped=avg((body(q)*truth)[odd]<0))
            if tag=='128_one':
                old=r['stats']['check']['methods'][k]
                assert xx['skill']==old['skill'] and xx['groups']==old['groups'] and xx['four']==old['four']
            peers[k]=xx
        out['panels'][tag]=peers
f=f'factor-{seed}.json'
if (p/f).exists():assert read(p/f)==out
else:emit(f,out)
print(seed,out['panels'])
PY
done
.venv/bin/python - <<'PY'
import itertools,math
import numpy as np
import torch
from src.identity import verify,CFG,ROOT,read,emit,sha
p=ROOT/'reports/20261224_cpu'
out=dict(release=verify(),posthoc=True,projections={})
for seed in CFG['seeds']:
    file=ROOT/'runs'/f'update-{seed}.pt'
    assert sha(file)==read(p/f'pair-{seed}.json')['sha']
    w=torch.load(file,weights_only=True,map_location="cpu")['w']
    # Noninitial rows only. Recompute QR on actual stored FP32 weights.
    D=w['d'][:8].numpy().astype(float)
    U=np.linalg.qr(D,mode='complete')[0][:,4:]
    assert np.linalg.matrix_rank(D)==4
    g=np.random.default_rng(132930)
    row=g.normal(size=(512,8)).astype(np.float32).astype(float)
    c=g.normal(size=(512,4))
    z=row+(c-row@U)@U.T
    v=z.astype(np.float32).astype(float)
    q=dict(read_price=float(abs((z-row)@D).max()),read_content=float(abs(z@U-c).max()),
        price_fp32=float(abs((v-row)@D).max()),content_fp32=float(abs(v@U-c).max()),
        derivative=float(abs(U.T@D).max()))
    assert max(q['read_price'],q['read_content'],q['derivative'])<1e-11
    out['projections'][str(seed)]=q
# Artificial scalar proof. Enumerate independent visible flips, hidden sign,
# and the two background orientations by binomial multiplicity.
k=16
mu=.75
v=mu**2+(1-mu**2)/k
weight=mu**2/v
loss=grad=prob=0.
for n,r,m in itertools.product(range(k+1),[-1,1],[-1,1]):
    p0=.5*math.comb(k,n)*.875**n*.125**(k-n)*(.875 if m>0 else .125)
    obs=r*(2*n/k-1)
    truth=r*m
    grad+=p0*(-2*obs*truth)
    loss+=p0*(truth-weight*obs)**2
    prob+=p0
np.testing.assert_allclose([prob,grad,1-loss],[1,-2*mu**2,mu**4/v],atol=1e-14,rtol=0)
out['example']=dict(k=k,grad_at_zero=grad,best_linear=weight,reduction=1-loss)
file='algebra.json'
if (p/file).exists():assert read(p/file)==out
else:emit(file,out)
print(out)
PY
.venv/bin/python - <<'PY'
from src.identity import read,ROOT,CFG
import json
folder=ROOT/'reports/20261224_cpu'
out={}
for seed in CFG['seeds']:
    f=read(folder/f'pair-{seed}.json')
    a=read(folder/f'factor-{seed}.json')
    out[str(seed)]={'main':{k:{'simple':v['arithmetic'],'split':v['split_raw'],'methods':v['methods']} for k,v in f['stats'].items() if k!='details'},'prices':f['stats']['details'],'extra':a['panels']}
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>看懂关系以后，还记得例外吗</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{max-width:1000px;margin:auto;padding:30px 20px 60px;background:#f5f4ee;color:#193b3b;font:16px/1.65 system-ui,"PingFang SC",sans-serif}
h1,h2,p{margin:0 0 9px}h1{font-size:clamp(25px,4vw,36px);letter-spacing:-.03em}h2{font-size:20px}
header,.controls,.opts{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
small,header,.hint{font-size:14px;color:#536968}
.controls{margin:19px 0 12px}.pill{padding:3px 9px;background:#f2e1d8;color:#884322;border-radius:4px}
button{border:1px solid #c9d4d2;background:white;font:inherit;color:inherit;cursor:pointer;padding:5px 13px;border-radius:6px}button[aria-pressed=true]{color:white;background:#125853;border-color:#125853}
section{background:white;border:1px solid #dbe3df;border-radius:15px;margin:16px 0;padding:19px 21px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.card{background:#e7f1ec;padding:13px 16px;border-radius:10px}.card strong{display:block;font-size:26px;font-variant-numeric:tabular-nums}.card:nth-child(2){background:#fbede3}.card:nth-child(3){background:#e8eff8}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:15px}th,td{border-bottom:1px solid #e2e8e4;text-align:right;padding:10px 7px}th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#4a6563}.track{background:#e4e6df;border-radius:4px;height:13px;overflow:hidden}.fill{height:100%;background:#1c8172}.amber{background:#c56b38}
.line{display:grid;grid-template-columns:140px 1fr 68px;gap:10px;align-items:center;margin:8px 0}.line b{text-align:right;font-variant-numeric:tabular-nums}
.note{background:#eef2ed;border-left:4px solid #407562;padding:12px 14px;margin:14px 0 0}
@media(max-width:680px){body{padding:17px 10px}.cards{grid-template-columns:1fr}.line{grid-template-columns:112px 1fr 62px;font-size:14px}section{padding:14px}button{padding:4px 10px}}
</style>
<header><span>BABEL　/　已发生行情　/　2026.12.24</span><span class="pill">人工机制实验 · 无真实市场结论</span></header>
<h1>看懂关系以后，还记得例外吗？</h1>
<p>人为让两段涨跌通常同向或通常相反，保留少量例外。先遮住部分变化让模型补，再把真实价格全部给它，检查它有没有改错自己看到的事实。</p>
<div class="controls"><div class="opts"><button data-s="873">种子 873</button><button data-s="874">种子 874</button></div>
<div class="opts"><button data-m="ordinary">普通更新</button><button data-m="cross">交叉调节</button><button data-m="prior">原状态</button></div></div>
<section><h2>正式对照 · 512 根，涨跌幅度有变化</h2>
<div class="cards" id="cards"></div><p class="note" id="read"></p>
<p class="hint">补价看相对猜零的均方误差降幅，负数表示更差。反常涨跌只在完整输入中核对原来被遮的例外位置。关系题要求同一底稿的四种反转全对。</p>
<div id="tbl" class="scroll"></div>
<p class="hint">关系题在完整输入保存后独立读取。中途换方向时，用同一读者分别问两段，八问都对才算通过一组。直接计算知道配对位置和计算公式。</p></section>
<section><h2>事后拆解 · 长度还是局部波幅</h2>
<p>同一批 128 根底稿，方向、影线和遮挡位置固定。将各段重复四次只检查长度和重复的影响，另将单位涨跌改为 1 至 3 个单位。</p>
<b>整根开、高、低、收同时准到半单位内</b><div id="bars"></div>
<div class="scroll" id="scales"></div><p class="hint">这里的例外包括完整底稿里所有反常位置，分母与上方不同。上涨被改成下跌或反过来才算方向翻转。重复片段没有新增独立历史。</p></section>
<section><h2>价格保护 · 独立的 128 段随机游走</h2><div id="prices" class="scroll"></div>
<p class="hint">远端影线响应检查改动一档以后，变动是否局限在该位置，和原始价位是否准确分开计。转折只认连续三次严格高低，不做报价取整。</p></section>
<p>两种子均未支持增加交叉门控。普通更新能利用背景，但没能同时守住反例和变化后的关系。人工条件给了两段的对应位置，未验证模型能从真实行情自己找到它们。</p>
<script>
const src=@@;let s='873',m='ordinary';
const id=x=>document.getElementById(x),pct=x=>(100*x).toFixed(2)+'%';
function table(head,rows){return '<table><thead><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function draw(){
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',!!(b.dataset.s===s||b.dataset.m===m)));
let v=src[s],a=v.main.long.methods[m],b=v.main.change.methods[m];
id('cards').innerHTML=[['遮住后，误差降幅',pct(a.skill)],['看全后，反常涨跌命中',pct(a.discordant_hit)],['完整向量，关系答对',a.groups+' / 128 组']].map(r=>'<div class="card">'+r[0]+'<strong>'+r[1]+'</strong></div>').join('');
id('read').textContent='中途换方向时，简单读者答对 '+b.split_groups+' 组。先还原价格再按已知配对计算，答对 '+b.decoded_arithmetic+' 组。';
id('tbl').innerHTML=table(['题目','四价命中','直接读关系','读价后计算两段','原价计算两段'],[['check','短窗'],['long','长窗'],['change','中途换方向']].map(([k,l])=>{let r=v.main[k].methods[m];return [l,pct(r.four),(k==='change'?r.split_groups:r.groups)+'/128',r.decoded_arithmetic+'/128',v.main[k].split+'/128']}));
let names=[['128_one','128 根 · 等幅'],['512_one','512 根 · 等幅'],['128_vary','128 根 · 变幅'],['512_vary','512 根 · 变幅']];
id('bars').innerHTML=names.map(([k,l])=>{let f=v.extra[k][m].four;return '<div class="line"><span>'+l+'</span><div class="track"><div class="fill '+(k.includes('vary')?'amber':'')+'" style="width:'+100*f+'%"></div></div><b>'+pct(f)+'</b></div>'}).join('');
id('scales').innerHTML=table(['底稿','常见涨跌命中','反常涨跌命中','反常方向翻转'],names.map(([k,l])=>{let q=v.extra[k][m];return [l,pct(q.other),pct(q.exceptions),pct(q.flipped)]}));
let c=v.prices[m];id('prices').innerHTML=table(['四价','早段四价','远端影线响应','转折召回','非转折误报'],[[c.four,c.early,c.old_response,c.turn_recall,c.turn_false].map(pct)]);
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{if(b.dataset.s)s=b.dataset.s;else m=b.dataset.m;draw()});draw();
</script></html>"""
page=page.replace('@@',json.dumps(out,separators=(',',':')))
p=folder/'explore.html'
if p.exists():assert p.read_text()==page
else:
    with p.open('x') as f:f.write(page)
PY
node - "$Z/reports/20261224_cpu/explore.html" <<'JS'
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const src=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
const buttons=[{s:'873'},{s:'874'},{m:'ordinary'},{m:'cross'},{m:'prior'}].map(dataset=>({dataset,setAttribute(k,v){this[k]=v}}))
const obj={},ctx=vm.createContext({document:{getElementById:k=>obj[k]??={},querySelectorAll:()=>buttons}})
vm.runInContext(src,ctx)
for(let seed of buttons.slice(0,2))for(let model of buttons.slice(2)){
 seed.onclick();model.onclick()
 assert.equal(buttons.filter(v=>v['aria-pressed']).length,2)
 assert.equal((obj.bars.innerHTML.match(/class="line"/g)||[]).length,4)
 assert(!/undefined|NaN|Infinity/.test(JSON.stringify(obj)))
 console.log(seed.dataset.s,model.dataset.m,obj.read.textContent)
}
JS
~~~
