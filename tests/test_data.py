import unittest
import numpy as np
from motionsense.data import LABELS, feature_vector, semantic_digest
from motionsense.experiments import splits, candidates


class DataTests(unittest.TestCase):
    def test_feature_shape(self):
        self.assertEqual(feature_vector([0]*561).shape,(1,561))
        for vector in ([0]*560,[0]*562,[float("nan")]*561,[float("inf")]*561,[1.01]*561):
            with self.subTest(length=len(vector)), self.assertRaises(ValueError):
                feature_vector(vector)
    def test_semantic_identity(self):
        x=np.zeros((2,561))
        labels=np.array(["LAYING","SITTING"])
        groups=np.array([1,2])
        names=[str(i) for i in range(561)]
        signature=semantic_digest((x,labels,groups,names))
        self.assertEqual(signature,semantic_digest((x.copy(),labels.copy(),groups.copy(),names.copy())))
        altered=x.copy()
        altered[0,0]=.01
        self.assertNotEqual(signature,semantic_digest((altered,labels,groups,names)))
        self.assertNotEqual(signature,semantic_digest((x,labels,groups[::-1],names)))
    def test_groups(self):
        groups=np.repeat(np.arange(21),6)
        y=np.tile(LABELS,21)
        x=np.zeros((len(y),561))
        for a,b in splits(x,y,groups,3,42):
            self.assertFalse(set(groups[a])&set(groups[b]))
            self.assertEqual(set(y[b]),set(LABELS))
    def test_models_are_pipelines(self):
        for name, model in candidates().items():
            self.assertEqual(list(model.named_steps),["scale","reduce","model"],name)


if __name__=="__main__":
    unittest.main()
