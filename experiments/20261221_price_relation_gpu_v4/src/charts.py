"""Export every step plus a compact, self-contained, offline chart."""

import json
import numpy as np
from .identity import atomic, save, CFG
from .delivery import arrays, stamp

TASKS = ["path", "delta", "mask", "relation", "pair"]
FILES = ["curves.html", "curves.json", "training.npz"]
COLUMNS = (
    [f"loss_{k}" for k in TASKS]
    + ["joint_preclip"]
    + [f"head_preclip_{k}" for k in TASKS]
    + [f"{m}_{k}" for m in ["norm", "share", "signed"] for k in TASKS]
    + [f"gram_{a}_{b}" for a in TASKS for b in TASKS]
    + [f"descent_{k}" for k in TASKS]
    + [
        "max_add_error",
        "endpoint_loss",
        "context_loss",
        "endpoint_norm",
        "context_norm",
    ]
)


def raw_log(trial):
    log = np.array([[r[k] for k in CFG["arms"]] for r in trial.log], dtype="f8")
    assert log.shape == (trial.step, 4, len(COLUMNS)) and np.isfinite(log).all()
    for j, flags in enumerate(CFG["arms"].values()):
        for h, v in enumerate(flags):
            if not v:
                assert not log[:, j, 14 + h].any()
    return log


def summarize(trial, curve, raw):
    data = dict(
        seed=trial.seed,
        weights=list(trial.weights),
        steps=trial.step,
        tasks=TASKS,
        arms=list(CFG["arms"]),
        semantic=curve,
        gradient=[],
    )
    width = CFG["summary_every"]
    for i in range(0, trial.step, width):
        z = raw[i : i + width]
        means = z.mean(0)
        point = dict(first=i + 1, last=i + len(z))
        for j, k in enumerate(CFG["arms"]):
            point[k] = {
                label: means[j, p : p + 5].tolist()
                for p, label in [
                    (0, "loss"),
                    (6, "head"),
                    (11, "norm"),
                    (16, "share"),
                    (21, "signed"),
                    (51, "descent"),
                ]
            }
            point[k].update(
                zero_steps=int((z[:, j, 5] == 0).sum()),
                clip_fraction=float((z[:, j, 5] > CFG["clip"]).mean()),
                delta_parts=means[j, 57:59].tolist(),
                delta_norms=means[j, 59:61].tolist(),
            )
        data["gradient"].append(point)
    return data


def publish(folder, trial, curve, final=False):
    raw = raw_log(trial)
    data = summarize(trial, curve, raw)
    save(folder / "curves.json", data)
    with atomic(folder / "curves.html") as tmp:
        tmp.write_text(
            PAGE.replace("@DATA@", json.dumps(data, allow_nan=False)), encoding="utf-8"
        )
    if final:
        arrays(
            folder / "training.npz",
            dict(
                data=raw,
                arms=np.array(list(CFG["arms"])),
                columns=np.array(COLUMNS),
                weights=np.array(trial.weights),
                steps=np.arange(1, trial.step + 1),
            ),
        )
        save(folder / "curves-stamp.json", {k: stamp(folder / k) for k in FILES})


PAGE = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>行情记忆 · 训练轨迹</title><style>
body{background:#f5f5f3;color:#193243;font:16px system-ui;margin:3% auto;padding:0 2%;max-width:1280px}h1{font-size:1.6em}p{line-height:1.65}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:14px}
article{background:white;padding:16px;border-radius:8px}svg{width:100%}text{font:13px system-ui;fill:#475563}button{border:1px solid #ddd;padding:10px 20px;background:white;font-weight:600}button.active{background:#143850;color:white}span{margin-right:12px}h3{margin:0 0 8px}small{display:block;margin:8px 0 16px}
</style><h1></h1><p id="mix"></p><nav></nav>
<p>语义曲线每 256 步重拟合一次相同规格的线性读头。训练面板取前 128 步的固定地址，监测面板使用独立校准时段。虚线只读 30 个学习坐标。仅看趋势，不挑最好的一步。悬停数据点可看数值。</p>
<main id="scores"></main>
<h2>共享编码器的梯度</h2><p>每步计算，每 64 步画一次平均。范数份额反映大小，有符号贡献允许互相抵消。实际更新的内积为正，代表本次参数变化沿该项的一阶下降方向。它不等于该任务分得的优化器步长。</p><main id="grads"></main>
<script>
const d=@DATA@,colors=['#006bad','#c64424','#027e66','#833cb3','#805b06'];
const tasks=['分段价格','差值','遮挡','连续关系','自然配对'];
document.querySelector('h1').textContent='行情记忆 · 种子 '+d.seed+' · 已更新 '+d.steps+' 步';
document.getElementById('mix').textContent='本轮锁定损失系数  '+tasks.map((k,i)=>k+' '+(d.weights[i]*100).toFixed(2)+'%').join(' · ');
function chart(target,title,labels,rows,unit=false){
 const values=rows.flatMap(r=>r.slice(1)).filter(Number.isFinite);
 if(!values.length)return;
 let lo=Math.min(0,...values),hi=Math.max(...values,unit?1:0);
 if(hi===lo)hi=lo+1;
 let X=t=>78+430*t/d.steps,Y=v=>187-166*(v-lo)/(hi-lo);
 let s='<h3>'+title+'</h3><small>'+labels.map((l,i)=>'<span style="color:'+colors[i]+'">'+l+'</span>').join('')+'</small><svg viewBox="0 0 540 222">';
 for(let j=0;j<=4;j++){
  const y=lo+(hi-lo)*j/4,t=Math.round(d.steps*j/4);
  s+='<path stroke="#e0e6e8" d="M78 '+Y(y)+' H508"/><text text-anchor="end" x="72" y="'+(Y(y)+4)+'">'+Number(y.toPrecision(3))+'</text><text x="'+X(t)+'" text-anchor="middle" y="210">'+t+'</text>';
 }
 labels.forEach((l,i)=>{
 let prev='',path='',dots='';
 for(const r of rows){
  const v=r[i+1];if(!Number.isFinite(v)){prev='';continue;}
  const x=X(r[0]),y=Y(v);
  path+=(prev?'L':'M')+x+' '+y;prev='p';
  dots+='<circle cx="'+x+'" cy="'+y+'" r="2.6" fill="'+colors[i]+'"><title>'+l+' · 第 '+r[0]+' 步 · '+v.toPrecision(5)+'</title></circle>';
 }
 s+='<path d="'+path+'" fill="none" stroke="'+colors[i]+'" stroke-width="2" '+(target==='scores'&&i>=2?'stroke-dasharray="5 4"':'')+'/>'+dots;
 });
 document.getElementById(target).insertAdjacentHTML('beforeend','<article>'+s+'</svg></article>');
}
function render(k){
 for(const b of document.querySelectorAll('button'))b.className=b.dataset.arm===k?'active':'';
 for(const id of ['scores','grads'])document.getElementById(id).innerHTML='';
 for(const [key,label] of Object.entries({role:'前高前低的三种关系 · 均衡召回',direction:'全窗涨跌 · 均衡召回',order:'最高最低出现顺序 · 均衡召回',quiet:'低波动后越界 · 召回',context:'同根换背景 · 相对零输出的误差改善',delta:'新增一根 · 相对零输出的误差改善',path:'分段价格 · 相对零输出的误差改善'})){
  const semantic=['role','direction','order','quiet'].includes(key);
  chart('scores',label,semantic?['训练','监测','训练·学习','监测·学习']:['训练','监测'],
    Object.keys(d.semantic).sort((a,b)=>a-b).map(s=>{let p=d.semantic[s][k];return [+s,p.train[key],p.held[key],p.train['learned_'+key],p.held['learned_'+key]]}),true);
 }
 for(const [key,label] of Object.entries({share:'加权梯度范数份额',signed:'对合梯度的有符号贡献',norm:'加权梯度范数',descent:'负梯度与实际参数变化的内积',head:'任务读头梯度范数',loss:'未加权损失'})){
   chart('grads',label,tasks,d.gradient.map(z=>[z.last,...z[k][key]]),key==='share');
 }
 chart('grads','差值内部加权梯度范数',['新增一根','同根换背景'],d.gradient.map(z=>[z.last,...z[k].delta_norms]));
 chart('grads','差值内部损失',['新增一根','同根换背景'],d.gradient.map(z=>[z.last,...z[k].delta_parts]));
}
d.arms.forEach((k,j)=>{let b=document.createElement('button');b.dataset.arm=k;b.onclick=()=>render(k);b.textContent=k+' · '+['均关闭','关系回传','配对回传','均回传'][j];document.querySelector('nav').append(b)});render('D');
</script></html>"""
