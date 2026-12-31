"""Graph layer correctness, invariance and synthetic-data leakage gates."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from water_network_ai.benchmark.gnn_data import topology,masks
from water_network_ai.benchmark.gnn_model import GraphRegressor,graph_operator,harmonic_head
from water_network_ai.benchmark.gnn_evaluate import snapshot_features,scenario_split,load_graph,make_rows,disjoint,fit_ridge,predict,scenario_errors
from water_network_ai.benchmark.manifests import read_json
ROOT=Path(__file__).resolve().parents[1];P=read_json(ROOT/"protocol/gnn.json")
A=np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]],np.float32)
class GraphTests(unittest.TestCase):
    def test_distinct_connected_graphs(self):
        seen=set()
        for n in sum(P["graphs"].values(),[]):
            edges,a,z,_,_=topology(n,1)
            self.assertEqual(a.shape,(16,16));self.assertEqual(np.linalg.matrix_rank(np.diag(a.sum(1))-a),15)
            seen.add(tuple(edges));self.assertTrue(np.isfinite(z).all())
        self.assertEqual(len(seen),6)
    def test_weighted_new_graphs(self):
        for name in ("wheel_mesh","branch_mesh"):
            _,a,_,_,_=topology(name,91,profile="variable_weighted")
            self.assertFalse(np.allclose(a[a>0],1));np.testing.assert_allclose(graph_operator(a,"sage").sum(1),np.ones(16),atol=1e-6)
    def test_harmonic_path(self):
        mask=np.array([True,False,False,True])
        np.testing.assert_allclose(harmonic_head(A,[0,np.nan,np.nan,3],mask),[0,1,2,3])
    def test_harmonic_no_sensor(self):
        with self.assertRaises(ValueError):harmonic_head(A,[1,2,3,4],np.zeros(4,bool))
    def test_gcn_normalization(self):
        b=graph_operator(A,"gcn");np.testing.assert_allclose(b,b.T)
        self.assertTrue((np.diag(b)>0).all())
    def test_sage_rows(self):np.testing.assert_allclose(graph_operator(A,"sage").sum(1),np.ones(4))
    def test_invalid_adjacency(self):
        with self.assertRaises(ValueError):graph_operator([[0,1],[0,0]],"gcn")
        with self.assertRaises(ValueError):graph_operator([[0,0],[0,0]],"sage")
    def test_hidden_input_values_ignored(self):
        z=np.array([3.,5.,4.,2.]);m=np.array([True,False,True,False])
        a=snapshot_features(A,z,np.array([32.,np.nan,31.,np.nan]),m)
        b=snapshot_features(A,z,np.array([32.,-999.,31.,999.]),m)
        for x,y in zip(a,b):np.testing.assert_allclose(x,y)
    def test_permutation_equivariance(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(2,4,5)).astype(np.float32);p=np.array([2,0,3,1])
        for mode in ("mlp","gcn","sage"):
            m=GraphRegressor(mode,5,(8,4),7)
            b=np.broadcast_to(graph_operator(A,mode),(2,4,4))
            bb=b[:,p][:,:,p]
            np.testing.assert_allclose(m.predict(x[:,p],bb),m.predict(x,b)[:,p],rtol=1e-5,atol=1e-6)
    def test_backprop_finite_difference(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(2,4,3)).astype(np.float32);y=rng.normal(size=(2,4)).astype(np.float32);h=np.ones((2,4),bool);h[:,0]=False
        for mode in ("mlp","gcn","sage"):
            m=GraphRegressor(mode,3,(4,3),32);b=np.broadcast_to(graph_operator(A,mode),(2,4,4))
            _,g=m.loss_grad(x,b,y,h,.0001)
            for j in (0,2,4):
                i=np.unravel_index(np.argmax(np.abs(g[j])),g[j].shape)
                old=m.params[j][i];eps=.001
                m.params[j][i]=old+eps;pos=m.loss_grad(x,b,y,h,.0001)[0]
                m.params[j][i]=old-eps;neg=m.loss_grad(x,b,y,h,.0001)[0]
                m.params[j][i]=old
                self.assertAlmostEqual((pos-neg)/(2*eps),float(g[j][i]),delta=.002)
    def test_weights_roundtrip(self):
        m=GraphRegressor("sage",5,(8,4),32);x=np.ones((1,4,5),np.float32);b=graph_operator(A,"sage")[None]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"model.npz";m.save(p)
            k=GraphRegressor("sage",5,(8,4),33).load(p)
            np.testing.assert_array_equal(m.predict(x,b),k.predict(x,b))
    def test_mask_determinism(self):
        a=masks(16,100,[.25,.5],1);np.testing.assert_array_equal(a,masks(16,100,[.25,.5],1))
        np.testing.assert_array_equal(a.sum(-1)[0],np.full(100,4));np.testing.assert_array_equal(a.sum(-1)[1],np.full(100,8))
    def test_group_split(self):
        for graph in sum(P["graphs"].values(),[]):
            parts=scenario_split(graph,P);ids=[i for v in parts.values() for i in v];self.assertEqual(len(set(ids)),100);self.assertEqual(len(ids),100)
            if graph in P["graphs"]["unseen"]:self.assertEqual(set(parts),{"unseen"})
    def test_data_integration_and_observed_copy(self):
        base=ROOT/"benchmarks/gnn"
        if not (base/"grid.npz").exists():self.skipTest("Generated synthetic graph archive not present")
        load_graph(base,"grid",P)
        a=make_rows(base,["grid"],"train",P);b=make_rows(base,["grid"],"selection",P);disjoint(a,b)
        with self.assertRaises(ValueError):disjoint(a,a)
        for fam in ("pressure_mean","head_mean","harmonic_head","ridge_residual"):
            y=predict(b,fam,{"ridge_residual":fit_ridge(a)})
            np.testing.assert_array_equal(y[b["mask"]],b["observed"][b["mask"]])
            self.assertEqual(len(scenario_errors(b,y)),20)
if __name__=="__main__":unittest.main()
