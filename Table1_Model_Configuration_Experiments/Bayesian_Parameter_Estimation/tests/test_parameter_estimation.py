import unittest
import numpy as np
import pandas as pd
from parameter_estimation import train_thresholds,discretise,fit_counts,predict,ESTIMATORS

class EstimatorTests(unittest.TestCase):
    def test_prior_values(self):
        self.assertAlmostEqual(ESTIMATORS['BDeu_ESS5'],5/54)
        self.assertEqual(ESTIMATORS['K2'],1.)
    def test_uses_train_quantiles(self):
        data=pd.DataFrame({'Temperature':[1,2,3,100], 'Humidity':[1,2,3,100], 'Visibility':[1,2,3,100]})
        th=train_thresholds(data.iloc[:3]);self.assertLess(th['Temperature'][1],4)
        result=discretise(data.iloc[3:],th);self.assertTrue((result==2).all())
    def test_smoothed_probabilities(self):
        counts=np.zeros((27,2),dtype=int);counts[0]=[3,1]
        x=np.array([[0,0,0]])
        pred_mle,p_mle=predict(counts,x,0.,0)
        pred_k2,p_k2=predict(counts,x,1.,0)
        self.assertEqual(int(pred_mle[0]),0)
        self.assertEqual(int(pred_k2[0]),0)
        self.assertAlmostEqual(p_mle[0],.25)
        self.assertAlmostEqual(p_k2[0],2/6)
    def test_unseen_configuration(self):
        counts=np.zeros((27,2),dtype=int)
        pred,p=predict(counts,np.array([[2,2,2]]),0.,1)
        self.assertEqual(p[0],.5)
        self.assertEqual(pred[0],1)

if __name__=='__main__':unittest.main()
