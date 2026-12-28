"""Inference on explicit frozen-feature packets; no image downloads or hidden assets."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from . import AdaDPR
from .core.model12 import prototype_scores


def load_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=True)
    if 'student' in state:
        state = state['student']
    model = AdaDPR().to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def validate_packet(p):
    required = {'x', 'q', 'area', 'origin', 'bank', 'labels', 'codes', 'angle', 'building'}
    if not required <= p.keys():
        raise ValueError('Missing fields: ' + ', '.join(sorted(required-p.keys())))
    n = len(p['area'])
    for name in ('x', 'q'):
        if p[name].shape != (2,n,768) or not np.isfinite(p[name]).all():
            raise ValueError(f'{name} must be finite [2,N,768]')
    codes, labels = p['codes'], p['labels']
    if codes.ndim != 1 or len(codes) < 2 or len(np.unique(codes)) != len(codes):
        raise ValueError('codes must contain at least two distinct integer class IDs')
    if not np.issubdtype(codes.dtype,np.integer) or not np.issubdtype(labels.dtype,np.integer):
        raise ValueError('Class IDs must be integers')
    if p['bank'].shape != (len(labels),768) or not np.isfinite(p['bank']).all():
        raise ValueError('bank must be finite [K,768]')
    if not set(labels.tolist()) <= set(codes.tolist()) or any(not np.any(labels==c) for c in codes):
        raise ValueError('Every runtime class needs at least one prototype')
    if p['origin'].shape != (n,) or not np.isin(p['origin'],[0,1]).all():
        raise ValueError('origin must be [N] with 0/1 date indices')
    if p['area'].shape != (n,) or not np.isfinite(p['area']).all() or (p['area']<0).any():
        raise ValueError('area must be finite nonnegative [N]')
    if np.asarray(p['angle']).size != 1 or not 0<float(p['angle'])<180:
        raise ValueError('angle must be a scalar in degrees between 0 and 180')
    if np.asarray(p['building']).size != 1 or int(p['building']) not in (0,1):
        raise ValueError('building must be a scalar boolean')
    if bool(p['building']) and not np.array_equal(codes,[0,1]):
        raise ValueError('Building protocol uses codes [0,1], with building ID 1')
    for name in ('x','q','bank'):
        if np.any(np.linalg.norm(p[name],axis=-1)==0):
            raise ValueError(f'{name} contains zero feature vectors')
    if 'masks' in p:
        if p['masks'].ndim != 3 or p['masks'].shape[0] != n or p['masks'].dtype != np.bool_:
            raise ValueError('Inference masks must be unpacked boolean [N,H,W]')
        if not np.array_equal(p['area'],p['masks'].sum((1,2))):
            raise ValueError('area must equal the pixel count of each inference mask')


def arguments(p, device='cpu'):
    validate_packet(p)
    value = lambda name,dtype:torch.as_tensor(p[name],dtype=dtype,device=device)
    # Regional features are normalized in comparison(); query and prototype
    # vectors follow the upstream normalized-feature input contract.
    return (value('x',torch.float32), F.normalize(value('q',torch.float32),dim=-1),
            value('area',torch.float32),value('origin',torch.long),float(p['angle']),
            F.normalize(value('bank',torch.float32),dim=-1),value('labels',torch.long),
            value('codes',torch.long),bool(p['building']))


def native(args):
    """Matched local training-free cosine/prototype baseline, not published scores."""
    x,q,area,origin,angle,bank,labels,codes,building=args
    cosine=(F.normalize(x[0],dim=-1)*F.normalize(x[1],dim=-1)).sum(-1)
    import math
    margin=(-cosine-math.cos(math.radians(angle)))/.1
    classes=codes[prototype_scores(q,bank,labels,codes).argmax(-1)]
    keep=(margin>0)&(classes[0]!=classes[1])
    if building:
        keep &= classes[origin,torch.arange(len(origin),device=origin.device)]==1
    return keep,classes,margin


def render(masks, keep, classes, codes, building=False):
    masks=np.asarray(masks,dtype=bool)
    binary=masks[np.asarray(keep,dtype=bool)].any(0)
    if building:
        return binary,np.empty((0,*binary.shape),dtype=bool)
    channels=[]
    for c in codes:
        use=np.asarray(keep,dtype=bool)&np.any(classes==c,axis=0)
        channels.append(masks[use].any(0))
    return binary,np.stack(channels)


@torch.inference_mode()
def predict(p,model=None,device='cpu',baseline=False):
    args=arguments(p,device)
    if baseline:
        keep,classes,gate=native(args)
    else:
        if model is None:raise ValueError('A trained checkpoint is required')
        gate,classes=model(*args)
        keep=gate>0
    result=dict(gate=gate.cpu().numpy(),keep=keep.cpu().numpy(),
                classes=classes.cpu().numpy(),codes=p['codes'])
    if 'masks' in p:
        result['binary'],result['participation']=render(p['masks'],result['keep'],result['classes'],p['codes'],bool(p['building']))
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--checkpoint',type=Path)
    cli.add_argument('--baseline',action='store_true')
    cli.add_argument('--device',default='cpu')
    args=cli.parse_args()
    if args.output.exists():cli.error('Output already exists; choose a new path')
    if not args.baseline and args.checkpoint is None:cli.error('--checkpoint is required unless --baseline is used')
    with np.load(args.input,allow_pickle=False) as z:p=dict(z)
    model=None if args.baseline else load_checkpoint(args.checkpoint,args.device)
    result=predict(p,model,args.device,args.baseline)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:np.savez_compressed(f,**result)
    print(f'Processed {len(result["keep"])} proposals; accepted {int(result["keep"].sum())}')


if __name__=='__main__':main()
