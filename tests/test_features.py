"""Unit tests for gym churn schema validation and feature engineering."""

import unittest

from src.features import (
    ENGINEERED_FEATURES,
    REQUIRED_FEATURE_COLUMNS,
    compute_engineered_row,
    validate_columns,
)


class TestGymChurnFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_row = {
            "gender": 1,
            "Near_Location": 1,
            "Partner": 0,
            "Promo_friends": 1,
            "Phone": 1,
            "Contract_period": 12,
            "Group_visits": 1,
            "Age": 28,
            "Avg_additional_charges_total": 120.0,
            "Month_to_end_contract": 6,
            "Lifetime": 3,
            "Avg_class_frequency_total": 2.5,
            "Avg_class_frequency_current_month": 1.0,
            "Churn": 1,
        }

    def test_validate_columns_passes_with_full_schema(self) -> None:
        validate_columns(self.sample_row.keys(), require_target=True)

    def test_validate_columns_raises_on_missing_column(self) -> None:
        cols = [c for c in REQUIRED_FEATURE_COLUMNS if c != "Lifetime"]
        with self.assertRaises(ValueError) as ctx:
            validate_columns(cols, require_target=False)
        self.assertIn("Lifetime", str(ctx.exception))

    def test_compute_engineered_row_values(self) -> None:
        feats = compute_engineered_row(self.sample_row)
        self.assertEqual(set(feats.keys()), set(ENGINEERED_FEATURES))
        self.assertAlmostEqual(feats["freq_drop"], -1.5, places=5)
        self.assertAlmostEqual(feats["spend_per_month"], 30.0, places=5)
        self.assertAlmostEqual(feats["contract_remaining_ratio"], 0.5, places=5)
        self.assertEqual(feats["is_new_member"], 0.0)

    def test_edge_cases_zero_lifetime_and_contract(self) -> None:
        edge = dict(self.sample_row)
        edge["Lifetime"] = 0
        edge["Contract_period"] = 0
        edge["Month_to_end_contract"] = 5
        feats = compute_engineered_row(edge)
        self.assertEqual(feats["is_new_member"], 1.0)
        self.assertAlmostEqual(feats["spend_per_month"], 120.0, places=5)
        self.assertEqual(feats["contract_remaining_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
