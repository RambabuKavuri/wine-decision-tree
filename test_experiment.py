import unittest
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

class ExperimentTests(unittest.TestCase):
    def test_empty_input_fails(self):
        with self.assertRaises(ValueError):
            DecisionTreeClassifier().fit(np.empty((0,2)),np.array([]))
    def test_single_row(self):
        m=DecisionTreeClassifier().fit([[2.,3.]],[1])
        self.assertEqual(m.predict([[2.,3.]])[0],1)
    def test_stratified_split_keeps_classes(self):
        X,y=load_wine(return_X_y=True)
        _,Xt,_,yt=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
        self.assertEqual(set(yt),{0,1,2})
    def test_confusion_matrix_shape(self):
        self.assertEqual(confusion_matrix([0,1,2],[0,1,1],labels=[0,1,2]).shape,(3,3))
    def test_duplicate_rows(self):
        m=DecisionTreeClassifier().fit([[1,1],[1,1],[5,5],[5,5]],[0,0,1,1])
        self.assertEqual(m.predict([[1,1]])[0],0)

if __name__=="__main__": unittest.main(verbosity=2)
