from collections.abc import Sequence
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from pandas.core.api import DataFrame

if find_spec("formulaic_contrasts") is None or find_spec("formulaic") is None:
    pytestmark = pytest.mark.skip(reason="formulaic_contrasts and formulaic not available")

from pertpy.tools._differential_gene_expression import LinearModelBase


@pytest.fixture
def MockLinearModel():
    class _MockLinearModel(LinearModelBase):
        def _check_counts(self) -> None:
            pass

        def fit(self, **kwargs) -> None:
            pass

        def _test_single_contrast(self, contrast: Sequence[float], **kwargs) -> DataFrame:
            pass

    return _MockLinearModel


@pytest.mark.parametrize(
    "formula,cond_kwargs,expected_contrast",
    [
        # single variable
        ["~ condition", {}, [1, 0]],
        ["~ condition", {"condition": "A"}, [1, 0]],
        ["~ condition", {"condition": "B"}, [1, 1]],
        ["~ condition", {"condition": "42"}, ValueError],  # non-existant category
        # no-intercept models
        ["~ 0 + condition", {"condition": "A"}, [1, 0]],
        ["~ 0 + condition", {"condition": "B"}, [0, 1]],
        # Different way of specifying dummy coding
        ["~ donor", {"donor": "D0"}, [1, 0, 0, 0]],
        ["~ C(donor)", {"donor": "D0"}, [1, 0, 0, 0]],
        ["~ C(donor, contr.treatment(base='D2'))", {"donor": "D2"}, [1, 0, 0, 0]],
        ["~ C(donor, contr.treatment(base='D2'))", {"donor": "D0"}, [1, 1, 0, 0]],
        # Handle continuous covariates
        ["~ donor + continuous", {"donor": "D1"}, [1, 1, 0, 0, 0]],
        ["~ donor + np.log1p(continuous)", {"donor": "D1"}, [1, 1, 0, 0, 0]],
        ["~ donor + continuous + np.log1p(continuous)", {"donor": "D0"}, [1, 0, 0, 0, 0, 0]],
        # Nonsense models repeating the same variable, which are nonetheless allowed by formulaic
        ["~ donor + C(donor)", {"donor": "D1"}, [1, 1, 0, 0, 1, 0, 0]],
        ["~ donor + C(donor, contr.treatment(base='D2'))", {"donor": "D0"}, [1, 0, 0, 0, 1, 0, 0]],
        [
            "~ condition + donor + C(donor, contr.treatment(base='D2'))",
            {"condition": "A"},
            ValueError,
        ],  # donor base category can't be resolved because it's ambiguous -> ValueError
        # Sum2zero coding
        ["~ C(donor, contr.sum)", {"donor": "D0"}, [1, 1, 0, 0]],
        ["~ C(donor, contr.sum)", {"donor": "D3"}, [1, -1, -1, -1]],
        # Multiple categorical variables
        ["~ condition + donor", {"condition": "A"}, [1, 0, 0, 0, 0]],
        ["~ condition + donor", {"donor": "D2"}, [1, 0, 0, 1, 0]],
        ["~ condition + donor", {"condition": "B", "donor": "D2"}, [1, 1, 0, 1, 0]],
        ["~ 0 + condition + donor", {"donor": "D1"}, [0, 0, 1, 0, 0]],
        # Interaction terms
        ["~ condition * donor", {"condition": "A"}, [1, 0, 0, 0, 0, 0, 0, 0]],
        ["~ condition + donor + condition:donor", {"condition": "A"}, [1, 0, 0, 0, 0, 0, 0, 0]],
        ["~ condition * donor", {"condition": "B", "donor": "D2"}, [1, 1, 0, 1, 0, 0, 1, 0]],
        ["~ condition * C(donor, contr.treatment(base='D2'))", {"condition": "A"}, [1, 0, 0, 0, 0, 0, 0, 0]],
        [
            "~ condition * C(donor, contr.treatment(base='D2'))",
            {"condition": "B", "donor": "D0"},
            [1, 1, 1, 0, 0, 1, 0, 0],
        ],
        [
            "~ condition:donor",
            {"condition": "A"},
            ValueError,
        ],  # Can't automatically resolve base category, because Formulaic builds a reduced-rank and full-rank factor internally
        ["~ condition:donor", {"condition": "A", "donor": "D1"}, [1, 1, 0, 0, 0, 0, 0, 0]],
        ["~ condition:C(donor)", {"condition": "A", "donor": "D1"}, [1, 1, 0, 0, 0, 0, 0, 0]],
    ],
)
def test_model_cond(test_adata_minimal, MockLinearModel, formula, cond_kwargs, expected_contrast):
    mod = MockLinearModel(test_adata_minimal, formula)
    if isinstance(expected_contrast, type):
        with pytest.raises(expected_contrast):
            mod.cond(**cond_kwargs)
    else:
        actual_contrast = mod.cond(**cond_kwargs)
        assert actual_contrast.tolist() == expected_contrast
        assert actual_contrast.index.tolist() == mod.design.columns.tolist()


def test_plot_multicomparison_fc_default_figsize(MockLinearModel, test_adata_minimal):
    """Test that plot_multicomparison_fc works with default figsize.

    Regression test for issue #755.
    When using default figsize, seaborn heatmap may not show xticklabels,
    causing a ValueError when trying to plot significance markers.
    """
    # Create mock results similar to what compare_groups would return
    results = []
    genes = ["GENE1", "GENE2", "GENE3", "IL5", "IL6", "IL10"]
    contrasts = ["contrast1", "contrast2"]

    for contrast in contrasts:
        for i, gene in enumerate(genes):
            results.append(
                {
                    "contrast": contrast,
                    "variable": gene,
                    "log_fc": 1.5 + i * 0.3,
                    "adj_p_value": 0.001 if i < 3 else 0.05,
                }
            )

    results_df = pd.DataFrame(results)

    # Create a mock model instance
    mod = MockLinearModel(test_adata_minimal, "~condition")

    # This should not raise ValueError: 'IL5' is not in list
    # even with default figsize (which may cause heatmap to hide labels)
    fig = mod.plot_multicomparison_fc(results_df, return_fig=True)
    assert fig is not None


def test_zero_contrast_vector_raises_error(MockLinearModel, test_adata_minimal):
    """Test that test_contrasts raises ValueError for all-zero contrast vector.

    Regression test for issue #693.
    When a contrast vector is all zeros (e.g., from a misspecified interaction),
    the method should raise a clear error instead of returning nonsense results.
    """

    class _MockWithTestSingle(MockLinearModel):
        def _test_single_contrast(self, contrast: Sequence[float], **kwargs) -> DataFrame:
            # Return a dummy dataframe - we should never get here with zero contrast
            return pd.DataFrame({"variable": ["gene1"], "log_fc": [0.0], "p_value": [np.nan]})

    mod = _MockWithTestSingle(test_adata_minimal, "~condition")

    # Zero contrast vector should raise ValueError
    zero_contrast = np.array([0.0, 0.0])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(zero_contrast)

    # Near-zero contrast from floating point artifacts
    near_zero = np.array([1e-17, 0.0])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(near_zero)

    # Contrast with NaN values
    nan_contrast = np.array([0.0, np.nan])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(nan_contrast)

    # Dict of contrasts with a zero vector should also raise
    contrasts_dict = {"valid": np.array([1.0, 0.0]), "invalid": np.array([0.0, 0.0])}
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(contrasts_dict)

    # Test that integer name (0) is properly formatted in error message
    contrasts_with_int_name = {0: np.array([0.0, 0.0])}
    with pytest.raises(ValueError, match="'0'"):
        mod.test_contrasts(contrasts_with_int_name)


def test_boolean_zero_contrast_raises_error(MockLinearModel, test_adata_minimal):
    """Boolean all-False contrast should raise ValueError.

    Regression test: bool dtype is not a subtype of np.number, so the validation
    block was previously skipped for boolean arrays.
    """

    class _MockWithTestSingle(MockLinearModel):
        def _test_single_contrast(self, contrast: Sequence[float], **kwargs) -> DataFrame:
            return pd.DataFrame({"variable": ["gene1"], "log_fc": [0.0], "p_value": [np.nan]})

    mod = _MockWithTestSingle(test_adata_minimal, "~condition")

    bool_contrast = np.array([False, False])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(bool_contrast)


def test_infinity_contrast_raises_error(MockLinearModel, test_adata_minimal):
    """Contrast containing +Infinity should raise ValueError.

    Regression test: np.isnan only catches NaN; +Inf was previously not caught.
    """

    class _MockWithTestSingle(MockLinearModel):
        def _test_single_contrast(self, contrast: Sequence[float], **kwargs) -> DataFrame:
            return pd.DataFrame({"variable": ["gene1"], "log_fc": [0.0], "p_value": [np.nan]})

    mod = _MockWithTestSingle(test_adata_minimal, "~condition")

    inf_contrast = np.array([np.inf, 1.0])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(inf_contrast)


def test_negative_infinity_contrast_raises_error(MockLinearModel, test_adata_minimal):
    """Contrast containing -Infinity should raise ValueError.

    Regression test: np.isnan only catches NaN; -Inf was previously not caught.
    """

    class _MockWithTestSingle(MockLinearModel):
        def _test_single_contrast(self, contrast: Sequence[float], **kwargs) -> DataFrame:
            return pd.DataFrame({"variable": ["gene1"], "log_fc": [0.0], "p_value": [np.nan]})

    mod = _MockWithTestSingle(test_adata_minimal, "~condition")

    neg_inf_contrast = np.array([-np.inf, 1.0])
    with pytest.raises(ValueError, match="all zeros or contains non-finite values"):
        mod.test_contrasts(neg_inf_contrast)
