"""Fast tests requiring no external dataset."""
import unittest
import numpy as np
from table1_membership import FAMILIES, FuzzyRules, RULES, exact_configuration_groups, rule_activation


class TestFuzzyMembership(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1., 3., 2.], [1., 3., 2.], [3., 5., 4.],
                           [5., 7., 6.], [7., 9., 8.], [9., 11., 10.]])
        self.y = np.array([0, 1, 0, 1, 0, 1])

    def test_27_rules(self):
        self.assertEqual(RULES.shape, (27, 3))

    def test_exact_grouping(self):
        groups = exact_configuration_groups(self.X)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_train_predict_every_family(self):
        for family in FAMILIES:
            model = FuzzyRules.fit(self.X, self.y, family)
            scores = model.predict_support(self.X)
            self.assertEqual(scores.shape, (len(self.X), 2))
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_allclose(scores.sum(axis=1), 1.0)
            self.assertTrue(set(model.predict(self.X)).issubset({0, 1}))

    def test_independent_family_fit(self):
        # Different membership geometry must be learned from each family.
        gauss = FuzzyRules.fit(self.X, self.y, "gaussian")
        sigmoid = FuzzyRules.fit(self.X, self.y, "sigmoid")
        self.assertFalse(np.allclose(
            rule_activation(self.X, gauss.centres, gauss.widths, "gaussian", 2),
            rule_activation(self.X, sigmoid.centres, sigmoid.widths, "sigmoid", 2),
        ))


if __name__ == "__main__":
    unittest.main()
