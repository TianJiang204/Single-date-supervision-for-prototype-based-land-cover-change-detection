"""Portable orchestration of the source-derived cached-feature training functions."""
import argparse
from pathlib import Path
import json
import torch
import cv2
from .core import progressive_warm12 as warm
from .core import train_progressive12 as joint
from .core.train_scratch12 import split_data, Supports
from .core.run12 import digest,read


def cache_files(root,data,ledger):
    """Resolve explicit input files; no discovery through historical directories."""
    names={'PROGRESSIVE_DATA.json':None,'DATA_LOCK.json':None,
           'OEM_SUPPORT.npz':ledger['oem_support']['data'],'WATER.npz':data['water']['pool']}
    for split in ('fit','cal','check'):
        for row in ledger['records'][split]:names['source/'+row['name']]=row['data']
    for row in data['common']['packets']:names['common/'+row['name']+'.npz']=row['sha256']
    for name,entry in data['footprint'].items():names['footprint/'+name+'.npz']=entry['sha']
    for split in ('fit','val'):names['query/'+split+'.npz']=data['episodes']['source'][split+'_sha']
    for seed in warm.QUERY_SEEDS:names['query/'+str(seed)+'.npz']=data['episodes']['schedules'][str(seed)]['sha256']
    for name,expected in names.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root):raise ValueError('Input path escapes cache root')
        if not p.is_file():raise FileNotFoundError(p)
        if expected is not None and digest(p)!=expected:raise ValueError('Input hash mismatch: '+name)
    return names


def code_hashes():
    here=Path(__file__).resolve().parent
    return {p.relative_to(here).as_posix():digest(p) for p in sorted(here.rglob('*.py'))}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,help='Prepared cache directory; training outputs are saved here')
    cli.add_argument('phase',choices=('validate','common','footprint','query_110201','query_110202','fit','select'))
    cli.add_argument('--view',choices=joint.VIEWS)
    cli.add_argument('--smoke',action='store_true',help='One update only; requires the real prepared cache')
    args=cli.parse_args()
    if args.phase=='fit' and args.view is None:cli.error('fit requires --view')
    if args.smoke and args.phase in ('validate','select'):cli.error('--smoke only applies to training phases')
    root=args.root.resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=read(root/'PROGRESSIVE_DATA.json')
    ledger=read(root/'DATA_LOCK.json')
    if data.get('target_access') is not False or ledger.get('target_access') is not False:
        raise ValueError('Source training manifests must declare target_access=false')
    if not data.get('weight_free') or not data.get('teacher_free'):
        raise ValueError('Source data must be task-weight-free and teacher-free')
    names=cache_files(root,data,ledger)
    for directory in ('warm','warm_v2'):(root/directory).mkdir(exist_ok=True)
    # This is a new portable execution identity; original source-lock hashes are
    # recorded separately and are never reused as a claim of a historical replay.
    spec=dict(schema='adadpr.portable.warm.v1',data=digest(root/'PROGRESSIVE_DATA.json'),
              ledger=digest(root/'DATA_LOCK.json'),code=code_hashes(),torch=str(torch.__version__),
              historical_weights=False,teacher_predictions=False,target_selection=False)
    if args.phase=='validate':
        for part in ('fit','cal','check'):split_data(root,part,ledger)
        print(json.dumps({'validated_files':len(names),'source_only':True}))
    elif args.phase=='common':warm.fit_common(root,spec,data,args.smoke)
    elif args.phase=='footprint':warm.fit_footprint(root,spec,data,args.smoke)
    elif args.phase.startswith('query_'):warm.fit_query(root,int(args.phase.split('_')[1]),spec,data,args.smoke)
    else:
        locks={}
        for name in warm.MODELS:
            lock=root/(name.upper()+'_LOCK.json')
            entry=read(lock)
            if entry['spec']!=spec:raise ValueError('Warm modules do not match the current data/code identity')
            directory='warm' if name=='footprint' else 'warm_v2'
            checkpoint=root/directory/entry['checkpoint']
            if digest(checkpoint)!=entry['weights']:raise ValueError('Warm checkpoint hash mismatch')
            locks[name]=digest(lock)
        combined=dict(spec,schema='adadpr.portable.progressive.v1',warm=locks,
                      views=list(joint.VIEWS),middle=list(joint.MIDDLE),joint=list(joint.STEPS))
        packets=split_data(root,'fit',ledger)
        banks=Supports(root,packets,ledger['oem_support'])
        if args.phase=='select':joint.select(root,combined,ledger,banks)
        else:
            joint.fit_projection(root,args.view,combined,data,packets,banks,args.smoke)
            if not args.smoke:joint.fit_joint(root,args.view,combined,packets,banks)


if __name__=='__main__':main()
