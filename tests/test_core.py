"""Deterministic synthetic checks, not benchmark replication."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from adadpr import AdaDPR
from adadpr.inference import predict,render,load_checkpoint
from adadpr.evaluate import counts,f1,evaluate_pairs
from adadpr.core.train_progressive12 import joint_loss,projection_loss
from adadpr.core.train_student12 import optim


def packet(codes=(2,3,4),n=8,side=48,seed=73):
    rng=np.random.default_rng(seed)
    masks=rng.random((n,side,side))>.35
    x=rng.normal(size=(2,n,768)).astype('float32')
    q=rng.normal(size=(2,n,768)).astype('float32')
    bank=rng.normal(size=(len(codes)*5,768)).astype('float32')
    for a in (x,q,bank):a/=np.linalg.norm(a,axis=-1,keepdims=True)
    return dict(x=x,q=q,bank=bank,codes=np.array(codes),labels=np.repeat(codes,5),
        masks=masks,area=masks.sum((1,2)),origin=np.arange(n)%2,
        angle=np.array(145.),building=np.array(codes==(0,1)))


class CoreChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.model=AdaDPR().eval()

    def test_parameter_identity_and_round_trip(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),295398)
        self.assertEqual(len(list(self.model.parameters())),20)
        p=packet()
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'model.pt'
            torch.save({'student':self.model.state_dict()},f)
            after=predict(p,load_checkpoint(f))
        before=predict(p,self.model)
        for k in before:np.testing.assert_array_equal(before[k],after[k])

    def test_write_path_cannot_change_gate(self):
        p=packet()
        before=predict(p,self.model)
        other=copy.deepcopy(self.model)
        with torch.no_grad():
            other.write_backbone.up.weight.normal_(0,1)
            other.regions.semantic.weight.normal_(0,1)
        after=predict(p,other)
        np.testing.assert_array_equal(before['gate'],after['gate'])
        np.testing.assert_array_equal(before['binary'],after['binary'])

    def test_runtime_class_reindexing(self):
        p=packet()
        before=predict(p,self.model)
        p['codes']=p['codes']+1000
        p['labels']=p['labels']+1000
        after=predict(p,self.model)
        np.testing.assert_array_equal(before['keep'],after['keep'])
        np.testing.assert_array_equal(before['classes']+1000,after['classes'])

    def test_date_exchange(self):
        for codes in [(2,3,4),(0,1)]:
            p=packet(codes)
            before=predict(p,self.model)
            p['x']=p['x'][::-1].copy();p['q']=p['q'][::-1].copy();p['origin']=1-p['origin']
            after=predict(p,self.model)
            np.testing.assert_allclose(before['gate'],after['gate'],atol=1e-6,rtol=0)
            np.testing.assert_array_equal(before['binary'],after['binary'])

    def test_empty_proposals_and_zero_truth_metrics(self):
        p=packet(n=0)
        out=predict(p,self.model)
        self.assertFalse(out['binary'].any())
        gt=np.zeros((4,4),dtype=bool)
        np.testing.assert_array_equal(counts(gt,gt,~gt),[0,0,0,16])
        self.assertEqual(f1([0,0,0,16]),0)

    def test_metrics_pool_counts_instead_of_window_f1(self):
        a=np.ones((2,2),dtype=bool);z=np.zeros_like(a)
        out=evaluate_pairs([('a',dict(binary=a,codes=np.array([1,2])),dict(binary=a,valid=a)),
                            ('b',dict(binary=a,codes=np.array([1,2])),dict(binary=z,valid=a))])
        self.assertAlmostEqual(out['binary_f1'],2/3)
        with self.assertRaises(ValueError):
            evaluate_pairs([('a',dict(binary=a,codes=np.array([1,2])),dict(binary=a,valid=a))]*2)

    def test_joint_and_projection_losses_have_finite_gradients(self):
        from adadpr.inference import arguments
        losses=[]
        for codes in [(0,1),(2,3,4)]:
            p=packet(codes)
            args=arguments(p)
            n=len(p['area']);c=len(codes)
            t=dict(usable=torch.ones(n,dtype=torch.bool),changed=torch.linspace(0,1,n),
                   endpoint=torch.ones((2,n),dtype=torch.bool),classes=torch.arange(2*n).reshape(2,n)%c,
                   truth=np.eye(4,dtype=bool),valid=np.ones((4,4),dtype=bool))
            y=torch.randint(0,2,(16,1 if codes==(0,1) else 1+c)).float()
            hit=torch.rand(n,16)>.5
            noise=torch.empty(2,n,c).uniform_(-.004,.004)
            losses.append(joint_loss(self.model,args,t,(hit,y),noise))
        loss=sum(losses)
        loss.backward()
        for p in self.model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        before=[p.detach().clone() for p in self.model.parameters()]
        optim(self.model).step()
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,self.model.parameters())))
        self.model.zero_grad(set_to_none=True)
        p=packet((2,3,4));args=arguments(p);n=len(p['area'])
        options=(args[5],args[6],args[7],args[3],False)
        t=dict(usable=torch.ones(n,dtype=torch.bool),changed=torch.linspace(0,1,n),
               endpoint=torch.ones(2,n,dtype=torch.bool),classes=torch.arange(2*n).reshape(2,n)%3,
               truth=np.eye(4,dtype=bool),valid=np.ones((4,4),dtype=bool))
        px=(torch.rand(n,16)>.5,torch.randint(0,2,(16,4)).float())
        loss=projection_loss(self.model.regions,args[0],args[1],torch.zeros(n),options,t,px)
        loss.backward()
        for p in self.model.regions.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())


if __name__=='__main__':unittest.main()
