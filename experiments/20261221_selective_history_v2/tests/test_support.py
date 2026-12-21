from types import SimpleNamespace
import numpy as np
from src.questions import find_wicks, WICK_GROUPS
from src.check_support import support

def test_no_len():
    q=np.zeros((25,2,735,4),dtype=np.int64)
    q[:,:,511,1]=1
    q[:,:,511,2]=-1
    for name,far,low in WICK_GROUPS:
        p=q.copy()
        p[:,:,8 if far else 510,2 if low else 1]=-3 if low else 3
        w=find_wicks(SimpleNamespace(grid=p),far,20000,low)
        assert len(w)==50 and (w[:,4]==2).all() and (w[:,5]==1).all()
        assert set(w[:,0])==set(range(25))

def test_support():
    assert support([('a',0,10),('b',0,20)], [0,0,1])==dict(parents=2,blocks=2,effective=2.,products=2)
