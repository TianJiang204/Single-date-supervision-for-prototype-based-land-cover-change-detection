"""Exercise all pretraining phases and projection on small synthetic cache data.

This fixture preserves cache counts and tensor contracts only. Its numbers have
no scientific interpretation and it is never a replacement for dataset assets.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import torch
from adadpr import train
from adadpr.core import progressive_warm12 as warm
from adadpr.core.run12 import digest


def write_json(p,j):p.write_text(json.dumps(j),encoding='utf8')


def features(labels,rng):
    values=rng.normal(0,.01,(*labels.shape,768)).astype('float32')
    values+=np.eye(768,dtype='float32')[labels]
    values/=np.linalg.norm(values,axis=-1,keepdims=True)
    return values


def make_cache(root):
    rng=np.random.default_rng(88)
    for d in ('source','common','footprint','query','warm','warm_v2'):(root/d).mkdir()
    full=np.ones((8,8),dtype=bool)
    masks=np.eye(8,dtype=bool)[:,:,None]*np.ones((1,1,8),dtype=bool)
    packed=np.packbits(masks,axis=-1)
    source={}
    for family in ('xbd','oem'):
        labels=np.arange(8)%2 if family=='xbd' else np.array([2,3,4,5,6,7,8,2])
        second=labels.copy();second[:4]=1-labels[:4] if family=='xbd' else np.roll(labels[:4],1)
        sem=np.repeat(np.stack([labels,second])[:,:,None],8,axis=2)
        codes=np.stack([labels,second])
        q=features(codes,rng)
        origin=np.where(labels==1,0,1).astype('int64') if family=='xbd' else np.arange(8)%2
        source[family]=dict(masks=packed,x=q.copy(),q_raw=q,origin=origin,sem=sem,valid=full)
    ledger=dict(target_access=False,records={})
    for split,parts in {'fit':(64,64),'cal':(24,16),'check':(40,16)}.items():
        ledger['records'][split]=[]
        for family,count in zip(('xbd','oem'),parts):
            for i in range(count):
                name=f'{family}_{split}_{i}.npz'
                p=root/'source'/name;np.savez_compressed(p,**source[family])
                parent=f'{family}_{split}_{i}'
                ledger['records'][split].append(dict(name=name,data=digest(p),family=family,groups=[parent],parents=[parent]))
    codes=np.repeat(np.arange(2,9),6)
    np.savez_compressed(root/'OEM_SUPPORT.npz',q=features(codes,rng),y=codes,parent=np.array([f'support_{i}' for i in range(len(codes))]))
    ledger['oem_support']=dict(data=digest(root/'OEM_SUPPORT.npz'))
    write_json(root/'DATA_LOCK.json',ledger)
    np.savez_compressed(root/'WATER.npz',x=features(np.full(4,6),rng),q=features(np.full(4,6),rng))
    data=dict(target_access=False,weight_free=True,teacher_free=True,common={'packets':[]},
              footprint={},water=dict(pool=digest(root/'WATER.npz'),rows=[dict(parent='water_a',count=2),dict(parent='water_b',count=2)]))
    raw=source['xbd'];changed=raw['sem'][0]!=raw['sem'][1]
    for group in ('xbd','building','tree','range','stable'):
        for role in ('fit','val'):
            name=f'{group}_{role}'
            p=root/'common'/(name+'.npz')
            fields=dict(features=raw['x'],pos=changed[:,0],stable=~changed[:,0],enabled=np.ones(8,dtype=bool))
            if role=='val':fields.update(masks=packed,gt=changed,valid=full)
            np.savez_compressed(p,**fields)
            data['common']['packets'].append(dict(name=name,role=role,group=group,sha256=digest(p)))
    footprint=dict(x=raw['x'],q=raw['q_raw'],masks=packed,origin=raw['origin'],q_ok=np.ones(8,dtype=bool),
                   valid=np.packbits(full,axis=-1),truth=np.packbits(changed,axis=-1))
    for i in range(445):
        name=f'foot_{i}';p=root/'footprint'/(name+'.npz')
        np.savez_compressed(p,**footprint)
        data['footprint'][name]=dict(sha=digest(p),groups=[])
    data['episodes']=dict(classes=list(range(2,9)),source={},schedules={})
    for split,perclass in [('fit',6),('val',2)]:
        y=np.repeat(np.arange(2,9),perclass)
        p=root/'query'/(split+'.npz')
        np.savez_compressed(p,q=features(y,rng),y=y,parent=np.array([f'{split}_{i}' for i in range(len(y))]))
        data['episodes']['source'][split+'_sha']=digest(p)
    support=np.arange(7)[:,None]*6+np.arange(5)[None,:]
    query=np.repeat((np.arange(7)*6+5)[:,None],16,axis=1)
    for seed in warm.QUERY_SEEDS:
        p=root/'query'/(str(seed)+'.npz')
        np.savez_compressed(p,support=np.repeat(support[None],512,axis=0),query=np.repeat(query[None],512,axis=0),
                            validation_banks=np.repeat(support[None],2,axis=0))
        data['episodes']['schedules'][str(seed)]=dict(sha256=digest(p))
    write_json(root/'PROGRESSIVE_DATA.json',data)


class CacheWorkflow(unittest.TestCase):
    def test_pretraining_and_projection_smoke(self):
        torch.set_num_threads(2);cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);make_cache(root)
            def run(*args):
                with patch('sys.argv',['adadpr.train',str(root),*args]):train.main()
            run('validate')
            for name in ('common','footprint','query_110201','query_110202'):run(name,'--smoke')
            # Synthetic warm states exercise downstream file contracts. They
            # are explicitly not trained or released manuscript checkpoints.
            spec=dict(schema='adadpr.portable.warm.v1',data=digest(root/'PROGRESSIVE_DATA.json'),
                      ledger=digest(root/'DATA_LOCK.json'),code=train.code_hashes(),torch=str(torch.__version__),
                      historical_weights=False,teacher_predictions=False,target_selection=False)
            for name in warm.MODELS:
                torch.manual_seed(101)
                model=warm.geometry(101) if name in ('common','footprint') else warm.Query()
                if name.startswith('query_'):torch.nn.init.zeros_(model.up.weight)
                folder='warm' if name=='footprint' else 'warm_v2'
                p=root/folder/(name+'_fixture.pt')
                torch.save(dict(model=model.state_dict()),p)
                write_json(root/(name.upper()+'_LOCK.json'),dict(spec=spec,checkpoint=p.name,weights=digest(p)))
            run('fit','--view','120201_110201','--smoke')
            self.assertFalse(list(root.glob('joint_*.pt')))


if __name__=='__main__':unittest.main()
