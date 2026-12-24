# 复算与交互检查

[独立目录](../../README.md)列出冻结源和原始执行顺序。原始输出采用独占创建。已归档的结果可直接使用以下检查，验证冻结提交、输入登记、两次进程的一致性、分组与分块汇总、配对区间和数学反例。无需重新生成原始运行文件。区间以分块抽取次数为权重重算。交互视图的脚本使用模拟 DOM 检查三个周期，未验证浏览器像素布局。

在项目根目录执行。

~~~bash
set -e
D=experiments/20261224_impression_revision_v1
export PYTHONPATH="$PWD/$D" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python - <<'PY'
from src.identity import ROOT, CFG, emit, read, sha, verify
from pathlib import Path
import numpy as np
import json
p=ROOT/'reports/20261224_cpu'
r=read(p/'result.json')
replay=read(p/'replay.json')
assert replay['result_sha']==sha(p/'result.json') and replay['release']==r['release']==verify()
for entry in [*read(ROOT/'experiment.json')['predecessor']['copied'],*read(ROOT/'experiment.json')['predecessor']['adapted']]:
    assert sha(entry['path'])==entry['sha256']
out=dict(release=r['release'],result=sha(p/'result.json'),periods={})
for k,data in r['periods'].items():
    n=data['n']
    assert data['skipped']+data['reference_windows']+n==CFG['sources'][k]
    assert all(sum(h)==n for h in data['address_counts'].values())
    blocks=np.array(data['blocks'])
    assert blocks[:,1].sum()==n
    assert abs(n*n/(blocks[:,1]@blocks[:,1])-data['effective'])<1e-9
    for t in ['year','fold','product']:
        assert sum(g['n'] for g in data[t].values())==n
        for i,name in enumerate(r['keys']):
            m=sum(g['n']*g['means'][name] for g in data[t].values())/n
            assert abs(m-data['means'][name])<1e-12
            assert abs(m-blocks[:,2+i].sum()/n)<1e-12
    samples=np.random.default_rng(CFG['seed']).integers(len(blocks),size=(CFG['draws'],len(blocks)))
    multi=np.stack([np.bincount(s,minlength=len(blocks)) for s in samples])
    draws=multi@blocks[:,2:]
    q={}
    for tag,v in data['contrasts'].items():
        a,b=tag.split('_vs_')
        i,j=r['keys'].index(a),r['keys'].index(b)
        ratio=1-blocks[:,2+i].sum()/blocks[:,2+j].sum()
        assert abs(ratio-v['relative'])<1e-12
        ci=np.quantile(1.-draws[:,i]/draws[:,j],[.025,.975])
        np.testing.assert_allclose(ci,v['interval'],atol=1e-12,rtol=0)
        q[tag]=[round(100*x,4) for x in (ratio,*ci)]
    out["periods"][k]=dict(n=n,blocks=len(blocks),products=len(data["product"]),relative_percent=q)
# Identity and counterexample for additive shift, fixed query and centered updates.
x=np.array([-1.,-.3,.4,2.1])
v=np.array([[2.,3.],[-1.,4.],[3.,0.],[2.,-1.]])
def soft(x): return np.exp(x-x.max())/np.exp(x-x.max()).sum()
w=soft(x)
assert np.allclose(soft(x+9),w)
m=w@v
assert np.linalg.norm(w@(v-m))<1e-13
# The same query mechanism can change its reply with an interaction.
u=soft(x+v@m)
assert np.linalg.norm(u@(v-m))>1e-3
out['example']=dict(no_change=float(np.linalg.norm(w@(v-m))),interaction=float(np.linalg.norm(u@(v-m))))
if not (p/'crosscheck.json').exists():emit('crosscheck.json',out)
else:assert read(p/'crosscheck.json')==out
print(json.dumps(out,ensure_ascii=False))
PY
.venv/bin/python - <<'PY'
from src.identity import ROOT,read
import json
p=ROOT/'reports/20261224_cpu'
numbers={k:dict(n=q['n'],products=len(q['product']),means=q['means'],contrasts=q['contrasts']) for k,q in read(p/'result.json')['periods'].items()}
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>看第二眼，究竟多知道了什么？</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 system-ui,"PingFang SC",sans-serif;color:#143335;background:#f3f4ef;max-width:1060px;margin:auto;padding:28px 22px 54px}
h1,h2,h3,p{margin:0 0 .5em}h1{font-size:clamp(24px,4vw,35px);letter-spacing:-.04em}h2{font-size:20px}h3{font-size:16px}
header,.line{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
small,label,.small{color:#526865;font-size:14px}article{background:#fff;border:1px solid #dbe1de;border-radius:16px;padding:18px 22px;margin:14px 0}
button,select{font:inherit;color:inherit;cursor:pointer;border-radius:7px;border:1px solid #c3cece;padding:6px 13px;background:#fff}
button[aria-pressed=true]{background:#104b50;color:white}
.row{display:grid;grid-template-columns:minmax(140px,1fr) 2.6fr 76px;gap:11px;align-items:center;margin:9px 0;font-size:14px}.track{background:#edf2ef;border-radius:4px;overflow:hidden}.bar{height:15px;background:#447081}.row:nth-child(4) .bar{background:#128976}.row b{text-align:right}
b{font-variant-numeric:tabular-nums}.note{font-size:16px;background:#edf4f0;padding:11px 16px;border-left:3px solid #168575}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{border-radius:10px;padding:15px 18px;background:#eaf1f5}.card+div{background:#eaf5ee}.card b{font-size:21px;display:block}
.flow{background:#f1f2ec;padding:14px 16px;border-radius:10px;text-align:center;margin:10px 0}
.arrow{text-align:center;color:#617779;font-size:20px}.plus{color:#006958}.minus{color:#a84223}
#contrasts{margin:12px 0}#contrasts div{display:grid;grid-template-columns:1.45fr .56fr .86fr;gap:6px;border-bottom:1px solid #eee;padding:6px 0}
#contrasts div span:last-child,#contrasts div b{text-align:right}#contrasts div:first-child{font-size:14px;color:#526865}
@media(max-width:640px){body{padding:18px 10px}article{padding:14px}.pair{grid-template-columns:1fr}.row{grid-template-columns:118px 1fr 54px;gap:6px}.row,#contrasts{font-size:13px}button{padding:5px 10px}}
</style><header><small>BABEL　/　2026.12.24　/　已收盘历史</small><small>训练区价格算术 · 无神经训练</small></header>
<h1>看第二眼，究竟多知道了什么？</h1>
<p>第一眼先看整窗 512 根的四段开高低收。第二眼只多看一处收盘价。12 个可选位置与 4 个已知收盘全部不计分，只核对其他 496 根。</p>
<article>
<div class="line"><div id="buttons"><button data-p="1">1 分钟</button> <button data-p="5">5 分钟</button> <button data-p="15">15 分钟</button></div><b id="sample"></b></div>
<h2 style="margin-top:16px">相比只看第一眼，其他位置的均方误差降低多少</h2>
<div id="bars"></div><p class="small">每窗价格误差除以整窗振幅后取平方，再对位置和窗口等权平均。长度按 25% 满格。基准均值为 <span id="base"></span>。</p>
<div class="note" id="decision"></div>
<h2 style="margin-top:17px">单独改变一个动作</h2>
<div id="contrasts"></div>
<p class="small">每行以它自己的对照作分母，正数表示改善。区间按同期各品种共用 28 日块重抽。主判要求一分钟组合比按振幅选点多降至少 1%，并同时满足其他约束。其他周期只作参考。</p></article>
<article><h2>架构建议 · 待验证</h2><p>四段是测量工具。实际网络仍保留全部逐根位置。</p>
<div class="flow"><b>同周期历史 [n,4] → 逐根感知 [n,d]</b><br>共用价格标尺 · 时间与价格旋转 · 路径注意力</div>
<div class="arrow">↓</div><div class="pair">
<div class="card"><h3>保持每一根可读</h3>每个位置都有自己的写入通路。单根影线、首开、同价和跳空不能被全局平均替代。</div>
<div class="card"><h3>先概括，再修正</h3>末根回看整段形成临时印象。局部背景调节新观察怎样影响周围位置。暂不加独立选点器。</div></div>
<div class="arrow">↓</div><div class="flow"><b>按位置共同写入一份 z [4096]</b><br>同一份存档可以精读四价，也可以检验结构。删除原行情以后再提问。</div>
<p class="small">本页只验证“一次额外观察”的价值。没有测量完整网络的四价精度、注意力层贡献或技术形态识别能力。</p></article>
<script>
const source=@@;
const id=x=>document.getElementById(x);
const pct=x=>(100*x).toFixed(3)+'%';
const bars=[['固定地址','fixed'],['最大振幅','range'],['只改变选址','choose'],['只改变修正','revise'],['两者一起改变','both'],['再给其他段顺序','context']];
const comparisons=[['只变选址，修正固定','choose_vs_range'],['只变修正，地址固定','revise_vs_range'],['改变两者，相对最大振幅','both_vs_range'],['修正已改变，再换地址','both_vs_revise'],['保留其他段先后，相对只数上涨段','context_vs_bag']];
function show(k){
 const d=source[k],m=d.means,c=d.contrasts;
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.p===k));
 id('sample').textContent=d.n.toLocaleString('en-US')+' 窗 · '+d.products+' 个品种';
 id('base').textContent=m.base.toFixed(7);
 id('bars').innerHTML=bars.map(([label,v])=>{let x=1-m[v]/m.base;return '<div class="row"><span>'+label+'</span><div class="track"><div class="bar" style="width:'+400*x+'%"></div></div><b>'+pct(x)+'</b></div>'}).join('');
 id('contrasts').innerHTML='<div><span>比较</span><b>降幅</b><span>95% 区间</span></div>'+comparisons.map(([l,t])=>{let v=c[t];return '<div><span>'+l+'</span><b class="'+(v.relative>0?'plus':'minus')+'">'+pct(v.relative)+'</b><span>'+v.interval.map(pct).join(' 至 ')+'</span></div>'}).join('');
 id('decision').textContent=({'1':'一分钟主判未通过。只改变修正方式的降幅比较稳定，同时改变选址反而抵消了部分收益。','5':'五分钟有组合收益，单改选址的区间跨过零。该观察不能替代一分钟主判。','15':'十五分钟只有 484 窗。组合收益的区间跨过零，单改修正的方向与其他周期一致。'})[k];
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.p));show('1')
</script></html>"""
html=html.replace('@@',json.dumps(numbers,separators=(',',':')))
if not (p/'explore.html').exists():
    with (p/'explore.html').open('x') as f:f.write(html)
else:assert (p/'explore.html').read_text()==html
PY
node - "$D/reports/20261224_cpu/explore.html" <<'JS'
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const s=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
const buttons=['1','5','15'].map(p=>({dataset:{p},setAttribute(k,v){this[k]=v}}))
const obj={},ctx=vm.createContext({document:{getElementById:k=>obj[k]??={},querySelectorAll:()=>buttons}})
vm.runInContext(s,ctx)
for(let b of buttons){
 b.onclick()
 assert.equal(buttons.filter(v=>v['aria-pressed']).length,1)
 assert.equal((obj.bars.innerHTML.match(/class="bar"/g)||[]).length,6)
 assert(!/undefined|NaN|Infinity/.test(JSON.stringify(obj)))
 console.log(obj.sample.textContent,obj.decision.textContent)
}
JS
~~~
