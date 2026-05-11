from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from mudata import MuData
from xarray import DataTree

import pertpy as pt

CWD = Path(__file__).parent.resolve()


sccoda = pt.tl.Sccoda()


@pytest.fixture
def adata():
    cells = pt.dt.haber_2017_regions()
    cells = sc.pp.subsample(cells, 0.1, copy=True)

    return cells


def test_load(adata):
    mdata = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    assert isinstance(mdata, MuData)
    assert "rna" in mdata.mod
    assert "coda" in mdata.mod


def test_prepare(adata):
    mdata = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Endocrine")
    assert "scCODA_params" in mdata["coda"].uns
    assert "covariate_matrix" in mdata["coda"].obsm
    assert "sample_counts" in mdata["coda"].obsm
    assert isinstance(mdata["coda"].obsm["sample_counts"], np.ndarray)
    assert np.sum(mdata["coda"].obsm["covariate_matrix"]) == 6


def test_run_nuts(adata):
    mdata = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Endocrine")
    sccoda.run_nuts(mdata, num_samples=1000, num_warmup=100)
    assert "effect_df_condition[T.Hpoly.Day10]" in mdata["coda"].varm
    assert "effect_df_condition[T.Hpoly.Day3]" in mdata["coda"].varm
    assert "effect_df_condition[T.Salmonella]" in mdata["coda"].varm
    assert "intercept_df" in mdata["coda"].varm
    assert mdata["coda"].varm["effect_df_condition[T.Hpoly.Day10]"].shape == (8, 7)
    assert mdata["coda"].varm["effect_df_condition[T.Hpoly.Day3]"].shape == (8, 7)
    assert mdata["coda"].varm["effect_df_condition[T.Salmonella]"].shape == (8, 7)
    assert mdata["coda"].varm["intercept_df"].shape == (8, 5)


def test_run_hmc_with_jax_key(adata):
    """Test that run_hmc works with JAX PRNGKey.

    Regression test for issue #883.
    JAX keys were incompatible with numpy's random.default_rng.
    """
    pytest.importorskip("jax")
    import jax.random as jr

    mdata = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Endocrine")

    # Create a JAX PRNGKey and pass it to run_hmc
    # This should not raise TypeError about JAX key incompatibility
    jax_key = jr.PRNGKey(42)
    sccoda.run_hmc(mdata, num_samples=100, num_warmup=50, rng_key=jax_key)

    assert "effect_df_condition[T.Hpoly.Day10]" in mdata["coda"].varm
    assert "effect_df_condition[T.Hpoly.Day3]" in mdata["coda"].varm
    assert "effect_df_condition[T.Salmonella]" in mdata["coda"].varm

    # Verify that different JAX seeds produce different initial parameters
    # (ensures the seed entropy is actually used, not silently mapped to 0)
    mdata2 = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata2 = sccoda.prepare(mdata2, formula="condition", reference_cell_type="Endocrine")
    jax_key2 = jr.PRNGKey(43)
    sccoda.run_hmc(mdata2, num_samples=100, num_warmup=50, rng_key=jax_key2)

    # Different seeds should produce different initial parameters
    init_params_1 = mdata["coda"].uns["scCODA_params"]["mcmc"]["init_params"]
    init_params_2 = mdata2["coda"].uns["scCODA_params"]["mcmc"]["init_params"]
    assert not np.allclose(init_params_1["alpha"], init_params_2["alpha"])


def test_run_hmc_with_integer_seed(adata):
    """Test that run_hmc still works with integer seeds.

    Ensures backward compatibility after #883 fix.
    """
    mdata = sccoda.load(
        adata,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Endocrine")

    # Integer seed should still work
    sccoda.run_hmc(mdata, num_samples=100, num_warmup=50, rng_key=42)

    assert "effect_df_condition[T.Hpoly.Day10]" in mdata["coda"].varm


def test_credible_effects(adata):
    adata_salm = adata[adata.obs["condition"].isin(["Control", "Salmonella"])]
    mdata = sccoda.load(
        adata_salm,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Goblet")
    sccoda.run_nuts(mdata)
    assert isinstance(sccoda.credible_effects(mdata), pd.Series)
    assert sccoda.credible_effects(mdata)["condition[T.Salmonella]"]["Enterocyte"]


def test_make_arviz(adata):
    adata_salm = adata[adata.obs["condition"].isin(["Control", "Salmonella"])]
    mdata = sccoda.load(
        adata_salm,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Goblet")
    sccoda.run_nuts(mdata)
    arviz_data = sccoda.make_arviz(mdata, num_prior_samples=100)
    assert isinstance(arviz_data, DataTree)


def test_plot_effects_umap(adata):
    """Test that plot_effects_umap works with scCODA results.

    Regression test for issue #780.
    scCODA uses 'Final Parameter' column while tascCODA uses 'Effect' column.
    """
    adata_salm = adata[adata.obs["condition"].isin(["Control", "Salmonella"])]
    mdata = sccoda.load(
        adata_salm,
        type="cell_level",
        generate_sample_level=True,
        cell_type_identifier="cell_label",
        sample_identifier="batch",
        covariate_obs=["condition"],
    )
    mdata = sccoda.prepare(mdata, formula="condition", reference_cell_type="Goblet")
    sccoda.run_nuts(mdata, num_samples=100, num_warmup=50)

    # Compute UMAP for the RNA modality
    sc.pp.pca(mdata["rna"])
    sc.pp.neighbors(mdata["rna"])
    sc.tl.umap(mdata["rna"])

    # This should not raise KeyError: 'Effect'
    fig = sccoda.plot_effects_umap(
        mdata, effect_name="effect_df_condition[T.Salmonella]", cluster_key="cell_label", return_fig=True
    )
    assert fig is not None
