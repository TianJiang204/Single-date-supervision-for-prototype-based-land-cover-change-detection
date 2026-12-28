"""Pool integer pixel counts before computing binary or class-participation F1."""
import argparse
import json
from pathlib import Path
import numpy as np


def counts(pred,truth,valid):
    if pred.dtype!=np.bool_ or truth.dtype!=np.bool_ or valid.dtype!=np.bool_:
        raise ValueError('Prediction, truth and valid arrays must be boolean')
    if pred.shape!=truth.shape or valid.shape!=truth.shape:
        raise ValueError('Prediction, truth and valid shapes must match')
    return np.array([np.count_nonzero(valid&pred&truth),np.count_nonzero(valid&pred&~truth),
                     np.count_nonzero(valid&~pred&truth),np.count_nonzero(valid&~pred&~truth)],dtype=np.int64)


def f1(tally):
    tp,fp,fn,tn=map(int,tally)
    return 2*tp/max(1,2*tp+fp+fn)


def evaluate_pairs(pairs):
    binary=np.zeros(4,dtype=np.int64)
    categories=None
    codes=None
    has_participation=None
    seen=set()
    for identifier,pred,truth in pairs:
        if identifier in seen:raise ValueError('Duplicate window ID: '+identifier)
        seen.add(identifier)
        current_mode='participation' in truth
        if has_participation is None:has_participation=current_mode
        if current_mode!=has_participation:raise ValueError('Participation truth is missing in part of the cohort')
        binary+=counts(pred['binary'],truth['binary'],truth['valid'])
        current=np.asarray(pred['codes'])
        if codes is None:codes=current
        if not np.array_equal(codes,current):raise ValueError('Runtime class order differs across windows')
        if 'participation' in truth:
            if not np.array_equal(codes,truth['codes']):raise ValueError('Truth class IDs/order differ from predictions')
            p,t=pred['participation'],truth['participation']
            if p.shape!=t.shape or p.shape[0]!=len(codes):raise ValueError('Participation channel shape mismatch')
            row=np.stack([counts(a,b,truth['valid']) for a,b in zip(p,t)])
            if categories is None:categories=np.zeros_like(row)
            categories+=row
        elif categories is not None:raise ValueError('Missing participation truth in part of the cohort')
    if not seen:raise ValueError('No windows')
    result=dict(windows=len(seen),binary_counts=binary.tolist(),binary_f1=f1(binary),codes=codes.tolist())
    if categories is not None:
        values=list(map(f1,categories))
        result.update(class_counts=categories.tolist(),class_f1=values,participation_macro_f1=float(np.mean(values)))
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path,help='JSON list of {id,prediction,truth}; paths relative to manifest')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Output exists; choose a new path')
    rows=json.loads(args.manifest.read_text(encoding='utf8'))
    def items():
        for row in rows:
            with np.load(args.manifest.parent/row['prediction'],allow_pickle=False) as a, np.load(args.manifest.parent/row['truth'],allow_pickle=False) as b:
                yield row['id'],dict(a),dict(b)
    result=evaluate_pairs(items())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
