"""Verify the final chain and summarize the original validation split."""
from final_v2 import BASE as root, DEV, t, read, require, validate_cache
from collections import Counter
import torch
import numpy as np


def report():
    q=root/'ptq'
    ident=read(q/'identity.json')
    for k,v in ident['hashes'].items():
        require(t.sha(q/k)==v,k)
    tr=read(root/'train.json')
    val=read(DEV/'val_samples.json')
    require(t.sha(root/'train.json')==ident['train'] and t.sha(DEV/'val_samples.json')==ident['validation'],'Dataset')
    y=np.array([a['label'] for a in val])
    classes=tr['classes']
    summary={}
    chain=[]
    def add(name,z,ref):
        m=t.metrics(y,z.numpy())
        require(all(abs(ref[k]-m[k])<1e-12 for k in ('accuracy','macro_recall','macro_f1')),'Metric')
        summary[name]=dict(m,minimum_recall=min(m['recall']))
    def verify(path,digest):
        require(t.sha(path)==digest,'Identity')
        chain.append(dict(path=str(path.relative_to(root)),sha256=digest))
        return torch.load(path,map_location='cpu',weights_only=True)
    for name,folder,n in [('teacher','teacher',30),('student','student/V4-B',60)]:
        choice=read(root/name/'selected.json')['selection']
        history=read(root/folder/'history.json')
        require(len(history)==n and choice['epoch']==max(history,key=lambda r:r['macro_f1'])['epoch'],'Selection')
        ck=verify(root/folder/choice['path'],choice['sha256'])
        add(name,ck['val_logits'],history[choice['epoch']-1])
    cache=root/'student/teacher_train.pt'
    require(t.sha(cache)==ck['config']['cache_sha256'],'Cache')
    validate_cache(torch.load(cache,map_location='cpu',weights_only=True),tr['train'],
                   dict(teacher=chain[0]['sha256'],classes=classes,manifest=ident['train']))
    for i,n in enumerate([15,18,27],1):
        d=root/f'prune/stage{i}'
        best=read(d/'best.json')
        hist=[read(d/f'epoch_{j:02}.json') for j in range(1,n+1)]
        require(max(hist,key=lambda r:(r['accepted'],r['macro_f1']))==best,'Selection')
        ck=verify(d/best['checkpoint'],best['sha256'])
        require(ck['parent_sha256']==chain[-2]['sha256'],'Parent')
        add('S'+str(i),ck['val_logits'],best)
    require(chain[-1]['sha256']==ident['checkpoint'],'PTQ parent')
    z=torch.load(q/'validation_logits.pt',map_location='cpu',weights_only=True)
    require(np.array_equal(z['labels'].numpy(),y),'Validation order')
    v=read(q/'validation.json')
    for k in ('cpu','int8'):
        add(k,z[k],v[k])
    limits=dict(accuracy=.82,macro_recall=.75,macro_f1=.76,minimum_recall=.55)
    passed={k:summary['int8'][k]>=threshold for k,threshold in limits.items()}
    cal=read(q/'calibration.json')
    require(len(cal)==1000 and Counter(a['label'] for a in cal)==Counter({i:100 for i in range(10)})
            and {r['sha256'] for r in cal}<={r['sha256'] for r in tr['train'][:7297]},'Calibration')
    params=read(q/'qparams.json')
    margin=min(l['accumulator_safety']['min_margin'] for l in params['layers'])
    secs=[read(root/k)['seconds'] for k in ('teacher/selected.json','student/selected.json','prune/complete.json')]
    result=dict(classes=classes,support=np.bincount(y).tolist(),metrics=summary,limits=limits,passed=passed,
                chain=chain,ptq_identity=t.sha(q/'identity.json'),seconds=secs,min_margin=margin)
    t.save_json(root/'summary.json',result)
    for k,s in summary.items():
        print(k,' '.join(f'{a*100:.2f}' for a in [*[s[m] for m in limits],*s['recall']]))
    print([r['path'] for r in chain],secs,margin,passed)
    print(params['geometry'],v['agreement'],v['lost'],v['gained'],v['cuda_changes'],v['folding'][-1]['max'])


if __name__=='__main__':
    report()
