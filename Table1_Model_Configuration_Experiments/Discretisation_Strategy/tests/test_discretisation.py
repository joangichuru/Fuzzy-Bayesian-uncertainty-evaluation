import sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from discretisation import thresholds_of, encode, infer, SCHEMES, raw_groups

class TestDiscretisation(unittest.TestCase):
    def setUp(self):
        self.train=pd.DataFrame({'Temperature':[1,2,3,4,5,6,7,8,9], 'Humidity':[10,20,30,40,50,60,70,80,90], 'Visibility':[2,3,4,5,6,7,8,9,10], 'Disease in number':[0,0,0,0,1,1,1,1,1]})
    def test_thresholds_training_only(self):
        test=self.train.copy();test.loc[0,'Temperature']=10000
        self.assertTrue(np.allclose(thresholds_of(self.train,'tertiles')['Temperature'],[11/3,19/3]))
        self.assertEqual(thresholds_of(self.train,'tertiles')['Temperature'],thresholds_of(self.train,'tertiles')['Temperature'])
    def test_encoding_three_states(self):
        for scheme in SCHEMES:
            arr=encode(self.train,thresholds_of(self.train,scheme))
            self.assertEqual(arr.shape,(9,3));self.assertTrue(((arr>=0)&(arr<=2)).all())
    def test_inference_probabilities_and_fixed_train(self):
        test=self.train.iloc[:2].copy();pred,p,th=infer(self.train,test,'tertiles')
        self.assertEqual(len(pred),len(test));self.assertTrue(np.all((p>=0)&(p<=1)))
        contaminated=test.copy();contaminated['Temperature']=[1000,2000]
        _,_,th2=infer(self.train,contaminated,'tertiles')
        self.assertEqual(th,th2)
    def test_identical_raw_rows_same_group(self):
        f=pd.concat([self.train,self.train.iloc[[2]]],ignore_index=True)
        group=raw_groups(f)
        self.assertEqual(group[2],group[-1])

if __name__=='__main__':unittest.main()
