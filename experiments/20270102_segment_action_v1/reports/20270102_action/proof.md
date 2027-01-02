# 等成本的整数反例

这是后加的数学证明，独立于已锁的行情判定。没有新增真实数据比较。取价格单位为对数基点。开等于前收，高低围绕开收中点对称，振幅固定 2。代码中高低等价格乘二，所以所有运算均为整数。按收盘从起点的位移每单位转四分之一圈，检查每一对区间边界，逐根反解并比较全部四价。这个恰好整圈的频率只为可手算，没有在行情上选参。

~~~python
from itertools import combinations
from collections import Counter
def rotate(p, k):
    x,y=p
    return ((x,y),(-y,x),(-x,-y),(y,-x))[k%4]
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def merge(a,b):
    d,g,x,y=a
    e,f,u,v=b
    return (d+e,g+f,*add((x,y),rotate((u,v),d)))
def left(a,b):
    d,g,x,y=a
    e,f,u,v=b
    return (e-d,f-g,*rotate((u-x,v-y),-d))
def check(n,m,sign):
    assert n>=7*m+2 and m>=2
    closes=[0]+[sign]*(4*m)+[0]+[-sign]*m+[-2*sign]*m+[-sign]*m+[0]*(n-7*m-2)
    assert len(closes)==n and closes[-1]==sum(closes)==0
    bars=[]
    rows=[]
    pref=[(0,0,0,0)]
    for o,c in zip([0]+closes,closes):
        h,l=o+c+2,o+c-2  # doubled prices
        assert l<=2*min(o,c)<=2*max(o,c)<=h
        rows.append((c-o,0,(h-l)//2,(h+l)//2-o-c))
        bars.append((2*o,h,l,2*c))
        d,g,r,w=rows[-1]
        pref.append(merge(pref[-1],(d,g,*rotate((r,w),d))))
        step=left(pref[-2],pref[-1])
        d,g,u,v=step
        r,w=rotate((u,v),-d)
        oo=pref[-2][0]+g
        cc=pref[-1][0]
        assert (2*oo,w+oo+cc+r,w+oo+cc-r,2*cc)==bars[-1]
    order=[(d,g,r,1) for d,g,r,w in rows]
    all_six=[sum(a[i]*b[j]-a[j]*b[i] for a,b in combinations(order,2)) for i,j in combinations(range(4),2)]
    assert all_six==[0]*6
    up=sum((x>0)-(x<0) for x in closes)
    spread=max(s[1] for s in bars)+min(s[2] for s in bars)
    assert up==sign*m and spread==-2*sign
    assert pref[-1][3]==sign*4*m
    unit=[(d,g,*rotate((r,w),d)) for d,g,r,w in rows]
    for start in range(n):
        t=(0,0,0,0)
        for end in range(start+1,n+1):
            t=merge(t,unit[end-1])
            assert t==left(pref[start],pref[end])
            assert merge(pref[start],t)==pref[end]
    return Counter(rows),pref[-1],up,spread
for n,m in [(64,8),(96,13),(512,70)]:
    a,b=[check(n,m,s) for s in (1,-1)]
    assert a[0]==b[0] and a[1][3]==-b[1][3]
    print(n,'four coordinates, occupancy sum, twice extreme sum',a[1:],b[1:])
~~~

64、96、512 根镜像前后的最后一个读数分别为 ±32、±52、±280。所有时间切法均与逐根合并相同。全部一阶总量和六项二阶先后量在两张图之间完全相同。每种长度有两个符号，核过 2 × (2,080 + 4,656 + 131,328) = 276,128 个区间，包含相邻情况。它们都由三对人工图生成，区间数只表示覆盖，不表示证据的独立性。
