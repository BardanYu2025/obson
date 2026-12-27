"""Self-contained report, with paired effects separated from the formal decisions."""

import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>读头训练预算与行情覆盖</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui;color:#122e40;background:#f4f6f7;margin:0}
main{max-width:1020px;margin:auto;padding:4vw 3vw}h1,h2{letter-spacing:-.025em;line-height:1.35}
small{font-weight:600;color:#00675c}section{background:white;border:1px solid #dee6e9;border-radius:12px;padding:20px;margin:18px 0;overflow:auto}
select{padding:8px;background:white;border:1px solid #aac1c9;border-radius:6px;margin:4px;color:inherit}
svg{width:100%;min-width:630px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;padding:7px;border-bottom:1px solid #e6ecef}
td:first-child,th:first-child{text-align:left}p{color:#496270}b{margin-right:16px}
</style>
<main><small>BABEL　/　冻结读头研究　 ·　描述性对照</small>
<h1>多看行情，还是多练几步？</h1>
<p>横向看同一批训练题练得更久的结果。纵向看相同更新次数、相同累计样本数下更换训练库的结果。原始的 16 遍择轮曲线另见 curves 目录。</p>
<div id="filters"></div><section><h2 id="title"></h2><div id="legend"></div>
<svg viewBox="0 0 875 320" id="plot" role="img" aria-label="给定更新次数下四组开发误差"></svg>
<div id="values"></div><p>横轴按观察点等距排列。第一点仅看早期训练，标准化已用各自整个训练库。从第二点起，各组都已看过各自全部训练题。</p></section>
<section><h2>差多少</h2><div id="base"></div>
<p>正数表示误差下降。相对对照的增益再扣除对照自身在同一变动中的改善。括号内为逐项 95% 配对时间块区间，未校正多重比较。跨零时方向不确定。</p>
<div id="result"></div><p id="support"></p></section>
<p>小库到中库增加不重叠历史与标签。同历史加密只增加预测时点。再到大库会同时增加边缘行情和时点。873-B 仅供敏感性检查。这里的曲线不用于挑选模型或预算。</p></main>
<script>
const [rows,eff]=__TABLE__;
const el=id=>document.getElementById(id);
const tasks={direction_1:"1 分钟方向",close_1:"1 分钟收盘变化",volatility_15:"15 分钟波动",direction_5:"5 分钟方向",close_5:"5 分钟收盘变化",direction_15:"15 分钟方向",close_15:"15 分钟收盘变化"};
const names={small:"小库",medium:"中库",interior:"同历史加密",large:"大库"};
const keys=Object.keys(names), colors=["#925491","#386cd3","#00806b","#c25b17"];
function pick(id,items,label="filters"){
 const s=document.createElement("select"); s.id=id;s.onchange=paint;
 for(const [k,v] of Object.entries(items)){s.add(new Option(v,k))}
 el(label).appendChild(s);
}
pick("arm",{"873-A":"873-A","874-A":"874-A","873-B":"873-B"});
pick("task",tasks);pick("reader",{linear:"线性读头",mlp:"非线性读头"});
pick("features",{content:"仅内容",content_scale:"内容和尺度"});
pick("relative_to",{self:"自身误差下降",raw:"相对原始价格的增益",initial:"相对未训练初值的增益"},"base");
function tab(h,r){return "<table><tr><th>"+h.join("</th><th>")+"</th></tr>"+r.map(x=>"<tr><td>"+x.join("</td><td>")+"</td></tr>").join("")+"</table>"}
const f=v=>v.toPrecision(6);
function paint(){
 const match=r=>["arm","task","reader","features"].every(k=>r[k]===el(k).value);
 const a=rows.filter(match), b=eff.filter(match).filter(r=>r.relative_to===el("relative_to").value);
 const steps=[...new Set(a.map(r=>r.step))], vals=a.map(r=>r.dev_error);
 const lo=Math.min(...vals),hi=Math.max(...vals),d=hi-lo||0.000001;
 const x=i=>120+i*227,y=v=>260-(v-lo)*226/d;
 el("title").textContent="开发误差越低越好　·　"+(a[0].task.startsWith("direction")?"三类 Brier 分数":"绝对误差（对数基点）");
 let svg="",legend="",lines=[];
 for(let i=0;i<=4;i++){
  const v=lo+i*d/4;
  svg+='<path stroke="#dfe7eb" d="M101 '+y(v)+'H841"/><text x="92" text-anchor="end" y="'+(y(v)+5)+'">'+f(v)+'</text>';
 }
 steps.forEach((s,i)=>svg+='<text text-anchor="middle" y="295" x="'+x(i)+'">'+s+' 步</text>');
 keys.forEach((k,i)=>{
  const data=a.filter(r=>r.pool===k),pts=data.map((r,j)=>x(j)+","+y(r.dev_error));
  legend+='<b style="color:'+colors[i]+'">● '+names[k]+'</b>';
  svg+='<polyline stroke="'+colors[i]+'" stroke-width="2.5" fill="none" points="'+pts.join(" ")+'"/>';
  data.forEach((r,j)=>svg+='<circle cx="'+x(j)+'" cy="'+y(r.dev_error)+'" r="4" fill="'+colors[i]+'"><title>'+names[k]+' '+f(r.dev_error)+'</title></circle>');
  lines.push([names[k],data[0].train_n,data[0].input_bars,...data.map(r=>f(r.dev_error))]);
 });
 el("plot").innerHTML=svg;el("legend").innerHTML=legend;
 el("values").innerHTML=tab(["训练库","题数","去重历史根数",...steps.map(s=>s+" 步")],lines);
 const label={history:"增加历史",density:"加密时点",additional_origins:"补齐边缘",combined:"中库至大库",training:"增加更新"};
 el("result").innerHTML=tab(["比较","起始","结束","增益","逐项区间"],b.map(r=>[label[r.effect],names[r.from_pool]+" "+r.from_step,names[r.to_pool]+" "+r.to_step,f(r.gain),"("+f(r.lower)+", "+f(r.upper)+")"]));
 const t=b[0];el("support").textContent="配对开发题 "+t.dev_n+" 条，时间块 "+t.blocks+" 个，有效块 "+t.effective.toFixed(2)+"。"+(t.qualified?"覆盖达到要求。":"覆盖不足。");
}paint();
</script></html>"""


def plot(rows, deltas, tmp):
    slim = [
        [r for r in records if r["features"] in ("content", "content_scale")]
        for records in (rows, deltas)
    ]
    data = json.dumps(slim, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    tmp.write_text(PAGE.replace("__TABLE__", data), encoding="utf-8")
