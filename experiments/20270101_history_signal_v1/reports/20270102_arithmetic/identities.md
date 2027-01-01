# 为什么能读到关系和鼓励直接表达关系要分开

这是完成市场算术后的有限枚举。真实数据的分区、公式和判据保持封存。使用均匀的四种符号组合。y 是两个符号的乘积，标签用两个单位向量。它只说明存在这种反例。

| r | 一次项 | 二次项 | 合计 |
|---:|---:|---:|---:|
| 0 | 0 | 0.250000 | 0.250000 |
| 0.1 | 0.005000 | 0.245025 | 0.250025 |
| 0.5 | 0.125000 | 0.140625 | 0.265625 |
| 0.9 | 0.405000 | 0.009025 | 0.414025 |

~~~python
import itertools
import numpy as np

x = np.array(list(itertools.product([-1., 1.], repeat=2)))
y = x.prod(1)
f = np.stack([y > 0, y < 0], 1).astype(float)
def v(r):
    return np.column_stack([np.sqrt((1-r*r)/2)*x, r*y])
def cov(h):
    return (h-h.mean(0)).T @ (f-f.mean(0))/len(x)
for j in range(20):
    h = x @ np.random.default_rng(j).normal(size=(10, 2)).T
    assert np.allclose(cov(h/np.linalg.norm(h,axis=1,keepdims=True)), 0)
for q,r in itertools.product([-1,-.1,0,.3,1], repeat=2):
    assert np.isclose((cov(v(q))*cov(v(r))).sum(), q*r/2)
for r in (0, .1, .5, .9):
    h = v(r)
    z = np.einsum('ni,nj->nij',h,h).reshape(4,-1)
    assert np.allclose((h@h.T)**2,z@z.T)
    a,b = [(cov(data)**2).sum() for data in (h,z)]
    assert np.allclose([a,b,a+b], [r*r/2,(1-r*r)**2/4,(1+r**4)/4])
    print(r,a,b,a+b)
~~~

[推导和用途限制](../../../../docs/babel/KLINE_HISTORY_SIGNAL.md)
