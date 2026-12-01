import unittest
from pathlib import Path
import numpy as np
from regression import LinearRegressionGD, regression_metrics, leave_one_out
from main import load_grades, FEATURES

class RegressionTests(unittest.TestCase):
    def test_known_line(self):
        X=np.arange(12,dtype=float).reshape(-1,1);y=3+2*X[:,0]
        m=LinearRegressionGD().fit(X,y)
        np.testing.assert_allclose(m.predict([[12]]),[27],atol=1e-5)
        self.assertTrue(m.converged_)
    def test_multiple_features_against_math_reference(self):
        rng=np.random.default_rng(5);X=rng.normal(size=(30,3));y=4+X@np.array([2,-3,.5])+rng.normal(0,.1,30)
        m=LinearRegressionGD().fit(X,y)
        # Only a TEST oracle uses lstsq. The project's model uses gradient descent.
        oracle=np.linalg.lstsq(np.column_stack([np.ones(len(X)),X]),y,rcond=None)[0]
        np.testing.assert_allclose(np.r_[m.intercept_,m.coef_],oracle,atol=1e-5)
    def test_constant_feature(self):
        m=LinearRegressionGD().fit(np.ones((5,1)),np.array([1,2,3,4,5]))
        np.testing.assert_allclose(m.predict([[1]]),[3],atol=1e-5)
    def test_bad_values(self):
        with self.assertRaises(ValueError):LinearRegressionGD().fit([[1],[np.nan]],[1,2])
    def test_metrics(self):
        m=regression_metrics([1,2,3],[2,2,2])
        self.assertAlmostEqual(m['MAE'],2/3);self.assertAlmostEqual(m['R2'],0)
    def test_heldout_target_cannot_change_its_prediction(self):
        X=np.arange(8,dtype=float).reshape(-1,1);y=2*X[:,0]+1
        a,b,_=leave_one_out(X,y);y[0]=999
        c,d,_=leave_one_out(X,y)
        self.assertAlmostEqual(a[0],c[0]);self.assertAlmostEqual(b[0],d[0])
    def test_actual_file_and_folds(self):
        d,info=load_grades(Path(__file__).parent/'data/CSC310AnonymizedGrades.csv')
        self.assertEqual(len(d),21);self.assertEqual(info['metadata_rows_removed'],1)
        self.assertAlmostEqual(d.iloc[0].Final_exam_pct,5.9/15*100)
        self.assertAlmostEqual(d.iloc[0][FEATURES[0]],74)
        X=d[FEATURES].to_numpy();y=d.Final_exam_pct.to_numpy()
        pred,base,diag=leave_one_out(X,y)
        self.assertTrue(all(v['converged'] and v['training_rows']==20 for v in diag))
        oracle=[]
        for i in range(len(y)):
            keep=np.arange(len(y))!=i
            coef=np.linalg.lstsq(np.column_stack([np.ones(keep.sum()),X[keep]]),y[keep],rcond=None)[0]
            oracle.append(np.r_[1,X[i]]@coef)
        np.testing.assert_allclose(pred,oracle,atol=1e-4)

if __name__=='__main__':unittest.main()
