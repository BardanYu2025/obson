from src import audit as a
import numpy as np


def checks():
    y=a.ranks(np.array([[100,96,104,100],[100,104,96,100]]))
    assert np.allclose(y,[[0,-.5,.5,0],[0,.5,-.5,0]])
    d1,d2=a.pairwise(y,np.array([0]),np.array([[0,1]]))
    for p in (0.,.2,.5,1.):
        assert abs(a.score(np.array([[p,1-p]]),d1,d2)[0]-np.sqrt(.5)*(1-p)**2)<1.e-12
    x=np.random.default_rng(1).normal(size=(24,512))
    t=np.arange(len(x))[:,None]*a.B+np.arange(735)
    q,b=a.past(t,np.array(["x"]*24),t[:,0]//a.B)
    assert len(q)==8 and np.all(b[:,-1]==q-1)
    assert np.allclose(a.shape64(x),a.shape64(x+np.arange(512)*.1))
    assert np.allclose(a.ranks(x),a.ranks(10+2*x))
    r=a.hidden(x,a.ranks(x[:,:32]),q,b,123)
    for u in r.values():
        assert u.shape==(8,) and (u>=0).all()
    for key,row in a.intact(x,q,b).items():
        assert all(len(y)==8 for y in row.values())
        assert a.cleared(a.gains(row,"rank",["rank"],t[q,0]),.002)==False
    assert np.allclose(a.questions(np.ones_like(x))["dwell"],.5)
    print("Toy eligibility, scores, ties, scale and detrending passed")


if __name__=="__main__":
    checks()
