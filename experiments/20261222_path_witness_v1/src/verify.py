"""An explicit post hoc representability witness. All tensors are artificial. Zero updates."""
import json
import math
from pathlib import Path
import torch
from path import Memory
from functions import digest,generated,tally,summary,rng
from pairs import test_set,measure

ROOT=Path(__file__).resolve().parents[1]
PLAN=json.loads((ROOT/'configs/plan.json').read_text())


def construct(scale):
    net=Memory('path')
    for p in net.parameters():
        p.zero_()
    op=net.writer.recall
    a=op.token[0].weight
    b=op.token[2].weight
    # SiLU(x) - SiLU(-x) = x. h[0:3] reproduce r, g, upper exactly over the reals.
    a[:3]=torch.eye(3)
    a[3:6]=-torch.eye(3)
    b[:3,:3]=torch.eye(3)
    b[:3,3:6]=-torch.eye(3)
    # On the clean cases, isolate the two types of intervening candle with finite parameters.
    a[6]=torch.tensor([0.,32.,-256.])
    a[7]=torch.tensor([0.,-32.,-256.])
    b[3,6]=b[4,7]=1/64
    op.frame.weight[0,3]=op.frame.weight[1,4]=1
    qkv=op.qkv.weight
    qkv[3,0]=-scale*math.sqrt(8)/1.5
    qkv[8,1]=1
    qkv[8,3]=-2
    qkv[8,4]=2
    qkv[16,2]=op.project.weight[0,0]=1
    net.linear.weight[0,3]=-1
    # For a numerical check only. This is a known inverse, not independent training.
    net.reader.load_state_dict(net.writer.state_dict())
    return net.eval()


def query(net,spec,scale,override):
    n,m,noise,count=spec
    x,y,size=test_set(n,m,noise,6972+m+n+int(noise),count)
    guess=torch.cat([net.guess(z,True,override) for z in x.flatten(0,1).split(32)])
    result=measure(guess,y,size)
    for k in ('base','losses'):
        result.pop(k)
    result['max_abs']=float((guess.reshape_as(y)-y).abs().max())
    if not noise and override is None:
        # All nonsource values are zero, both source logits have opposite signs.
        s=scale*math.sin(m*math.pi/4)**2
        wanted=math.exp(s)
        other=math.exp(-s)
        prob=wanted/(n-2+wanted+other)
        alt=y.view(count,4,4)[:,[1,0,3,2],:].reshape_as(y)
        theory=prob*(y+alt*math.exp(-2*s))
        result.update(score=s,native_support=prob,theory_max_abs=float((guess.reshape_as(y)-theory).abs().max()))
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    result={}
    for scale in PLAN['scales']:
        net=construct(scale)
        row=dict(weight_sha=digest(net),params=sum(p.numel() for p in net.parameters()))
        for name,spec in PLAN['cases'].items():
            row[name]=query(net,spec,scale,None)
        for other in ['sum','local']:
            row['replace_'+other]=query(net,PLAN['cases']['far'],scale,other)
        for i,key in enumerate(['ordinary','stress']):
            x=generated(rng(66953+i),64,bool(i))
            z=torch.cat([net.writer.write(c).half().float() for c in x.split(8)])
            y=torch.cat([net.reader.recover(c) for c in z.split(8)])
            y[:,0,1]=0
            row[key]=summary([tally(y,x,torch.full((64,),512))])
        result[str(scale)]=row
    mainrow=result['24']
    pos=all(mainrow[k]['hit']>=.8 and mainrow[k]['relative']<=.25
            and mainrow[k]['theory_max_abs']<.003 for k in ['short','far','twice','thrice'])
    result['expressible_clean']=pos
    result['fit_performed']=False
    result['allow_gpu']=False
    out=ROOT/'reports/20261222_cpu'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'witness.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print('Clean representability only',pos)


if __name__=='__main__':
    main()
