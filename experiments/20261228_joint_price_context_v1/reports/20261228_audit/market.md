# 真实价格只算题量与误差集中度

[冻结的数据入口](../../src/market.py) · [盘点记录](market.json) · [极端窗口和稳健导数复算](concentration.json)

只读取训练期真实月份合约的一分钟 OHLC。按封存清单核验两个输入文件，再从连续有效段取不重叠 512 根满窗。39,681 窗中，八个品种 AP、IM、SR、au、eg、jd、nr、sc 整组隔离，其余 31 个品种在北京时间 2021 年 1 月 1 日切开，跨界的 31 窗弃用。未拟合真实模型。若正式实验对全部品种都做价格训练，就只能称新关系在八品种上的迁移。要检验完整的跨品种能力，连价格主任务和训练校准也得排除这八个品种。

每个新跨度取 16 个时间格，早、晚各八。对 64 个组合，问早格最高价是否严格位于晚格最高与最低之间。边界相等不当正负例。若任意两早、两晚构成两正两负且交叉的四问，整个母窗算一次。不能将分组筛选条件喂给模型，也不能只在有题的窗上估计整体准确率。

|母窗划分|总窗|96 根|192 根|384 根|
|---|---:|---:|---:|---:|
|初段 31 品种|24,012|10,427|11,354|12,204|
|后段 31 品种|9,901|5,010|5,137|5,125|
|单列 8 品种|5,737|2,814|2,887|2,889|

单列组各跨度均有全部八品种、超过 71 个有效 28 日时间块。跨度间共用母窗，前次已经检查过其中部分数量。这里不能代替 2023–2024 年的开发资格检查。训练样本只占历史库的一部分，正式重训须另核所有窗口、同源分钟和合约归属。旧重建模型还使用 5、15 分钟与短窗，本表不替代它们。

## 为什么要防止损失被少数跳空支配

每个问题在初段母窗上减去该位置的平均答案，按每窗剩余平方和由大到小排。下表是前 1% 母窗所占平方能量，不涉及任何模型预测。E 表示过程表每窗平方能量，末列是 (ΣE)²/ΣE²，用来衡量集中度，与日历块的有效数不同。

|末段|总距离 D|双向去均值 C|过程 T|过程能量折合等权窗数|
|---|---:|---:|---:|---:|
|64|27.92%|17.20%|31.64%|850|
|128|24.30%|16.90%|23.45%|1,485|
|512|14.83%|12.48%|22.52%|143|

预先的单项 50% 提醒线未触发，但最后一格值得追查。事后发现沪银 SHFE.ag202006 的一个满窗占 512 根过程表平方能量的 **8.21%**。其中两处跨休市间隔后的开收跳动幅度约为 598 和 1,035 对数基点，后根时刻分别是 2020-03-16 和 03-17 的 09:00。均在同一合约内，不能当成换月，也不能据此删除价格。算术上暂扣这一窗且不重估全体均值，其余能量折合等权窗数由全体的 143 变为约 3,667。它说明单个样本能影响总损失，不能由此推断它在真实模型中的梯度份额。

作为尺度诊断，设标准化后目标为 h，比较全答均值时的输出端导数。平方损失按 h 计，平滑绝对损失 √(1+h²)−1 按 h/√(1+h²) 计。后者让全窗过程的最大单窗导数平方份额降至 0.015% 左右。这个事后计算没有训练网络，也没有修改本轮的平方损失和判据。归一化还会压低真实罕见冲击的权重，不能从它直接宣称优化方案有效。

## 事后复算

```bash
.venv/bin/python - experiments/20261228_joint_price_context_v1 experiments/20261224_price_geometry_gpu_v1/runs/offline/test-inputs <<'PY'
from pathlib import Path
import sys, json, numpy as np
root,source=map(Path,sys.argv[1:])
sys.path.insert(0,str(root/'src'))
import market
rows,hold=market.windows(source)
a=np.memmap(source/'bars.i8',mode='r',dtype='<i8').reshape(-1,5)
get=[w for w in rows if w[0] not in hold and a[w[2]+511,0]<np.datetime64('2021-01-01','m').astype(int)]
assert len(get)==24012
starts=np.array([w[2] for w in get])
results={}
for n in (64,128,512):
    tables=[]
    for q in np.array_split(starts,80):
        u=a[q[:,None]+np.arange(512),1:]
        x=1e4*np.log(u/u[:,0:1,0:1])
        s=((x[...,1]-x[...,2]).sum(1)+np.abs(x[:,1:,0]-x[:,:-1,3]).sum(1))/512
        y=x[:,-n:]/np.where(s>0,s,1.)[:,None,None]
        v=y.mean(-1).reshape(len(q),16,-1)
        h=v-v.mean(-1,keepdims=True)
        tables.append(h[:,:8]@h[:,8:].transpose(0,2,1)/h.shape[-1])
    t=np.concatenate(tables)
    p=((t-t.mean(0))**2).mean((1,2))
    info=[]
    for j in np.argsort(-p)[:3]:
        prod,name,i=get[j]
        q=a[i:i+512]
        x=1e4*np.log(q[:,1:]/q[0,1])
        abs_gap=np.abs(x[1:,0]-x[:-1,3])
        gap_at=abs_gap.argsort()[-2:][::-1]
        info.append(dict(product=prod,contract=name,start=i,share=float(p[j]/p.sum()),
                         span_bp=float(x[:,1].max()-x[:,2].min()),
                         window_scale=float((abs_gap.sum()+(x[:,1]-x[:,2]).sum())/512),
                         two_largest_gaps=[dict(after_bar=int(k)+1,abs_bp=float(abs_gap[k]),elapsed=int(q[k+1,0]-q[k,0]),datetime=str(np.datetime64(int(q[k+1,0]),'m'))) for k in gap_at]))
    # Compare bounded influence of the pseudo-Huber derivative at the calibration mean only.
    h=(t-t.mean(0))/np.sqrt(p.mean())
    g=(h*h/(1+h*h)).mean((1,2))
    results[n]=dict(top=info,effective=float(p.sum()**2/(p@p)),
              effective_without_largest=float((p.sum()-p.max())**2/(p@p-p.max()**2)),
              smooth_l1_top_grad_share=float(g.max()/g.sum()),smooth_l1_effective=float(g.sum()**2/(g@g)))
print(json.dumps(results,ensure_ascii=False,indent=2))
PY
```
