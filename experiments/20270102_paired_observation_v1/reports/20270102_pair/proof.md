# 写入两项价格自由度互换的算术复核

[数学说明第五节](../../../../docs/babel/KLINE_PAIRED_OBSERVATION_250.md) · [研究范围](review.md)

封存后单独核对的有理数恒等式。没有使用真实行情、未用作选择或修改判据。数组下标从零计数。程序只在内存枚举十二组整数输入。每行输出背景、原本的实体投影、两种后段的开收及两种关系读数。

~~~python
from fractions import Fraction as F
n=2048
h=[F(0)]*n
e=h.copy()
p=[F(100),F(103),F(97),F(100)]*512
for i,v in [(4,1),(8,-1)]:
    for j in (0,3): p[4*i+j]+=v
for i,v in [(36,1),(40,-1)]:
    for j in (0,3):
        h[4*i+j]=F(v,2)
        e[4*i+j]=F(1 if j==0 else -1,2)
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def move(x,v,t):return [a+t*b for a,b in zip(x,v)]
def swap(x):
    d=move(h,e,-1)
    return move(x,d,-dot(x,d))
def delete(x):return move(x,e,-dot(x,e))
assert dot(h,e)==0 and dot(e,e)==dot(h,h)==1
def example(s,t):
    x=move(move(p,e,t),h,2*s)
    assert all(0<l<=min(o,c)<=max(o,c)<=r for o,r,l,c in zip(x[::4],x[1::4],x[2::4],x[3::4]))
    y=swap(x)
    assert dot(e,y)==2*s and dot(h,y)==t and swap(y)==x and dot(x,x)==dot(y,y)
    assert all(a.denominator==1 for a in x+y)
    return x,y
h0,p0=h,p
for a in (-1,1):
    h=[a*v for v in h0]
    p=p0.copy()
    for i,v in [(4,a),(8,-a)]: p[4*i]=p[4*i+3]=100+v
    for t in (-2,0,2):
        x,y=example(a,t)
        u,v=example(-a,t)
        assert delete(y)==delete(v) and x[0]==u[0]
        assert max(abs(a-b) for a,b in zip(x,u))==2
        assert dot(e,y)==2*a and dot(e,v)==-2*a
        print(a,t,[x[4*i+j].numerator for i in (36,40) for j in (0,3)],
              [u[4*i+j].numerator for i in (36,40) for j in (0,3)],dot(e,y),dot(e,v))
~~~

| 第 5、9 根方向 | 原实体投影 | 后段甲读数 | 后段乙读数 | 删除后 |
|---|---|---:|---:|---|
| 负 | −2、0、2 分别核对 | −2 | 2 | 同一行内每个实体值下，两份剩余记录逐数相同 |
| 正 | −2、0、2 分别核对 | 2 | −2 | 同一行内每个实体值下，两份剩余记录逐数相同 |

全部断言通过。给定完整 y 时逐项无误。固定读取方向删除后，任一确定性读法至少在一份记录上产生一个单位或更大的最大误差。前提是没有额外的原始价格或编码缓存。这是构造证明，不能移用于带其他旁路的神经网络。
