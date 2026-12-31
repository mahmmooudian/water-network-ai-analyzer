import unittest
import numpy as np
import pandas as pd
from water_network_ai.benchmark.support import SupportEnvelope
class SupportTests(unittest.TestCase):
    def test_fit_acceptance_and_reject_nonfinite(self):
        f=pd.DataFrame({"partition":["train","train"],"x":[0.,10.],"y":[1.,3.]})
        e=SupportEnvelope.fit(f,["x","y"])
        np.testing.assert_array_equal(e.accepts([[0,1],[11,3.2],[12,1],[1,np.nan]]),[True,True,False,False])
    def test_reject_fit_nontraining(self):
        with self.assertRaises(ValueError):SupportEnvelope.fit(pd.DataFrame({"partition":["test"],"x":[1]}),["x"])
    def test_invalid_bounds_and_shape(self):
        with self.assertRaises(ValueError):SupportEnvelope([2],[1])
        with self.assertRaises(ValueError):SupportEnvelope([0],[1]).accepts([[1,2]])
if __name__=="__main__":unittest.main()
