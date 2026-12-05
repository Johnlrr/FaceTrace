"""Synthetic contract checks; never load detector scores or face images."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score


def design(local=False, dev=False):
    """Six groups, two real clusters per group, distinct fake source per test fold."""
    sources = ("commercial_tools", "stylegan3", "StableDiffusion1.5",
               "StableDiffusion_Inpainting", "DCFace", "STARGAN")
    rows = []
    for group, source in enumerate(sources, 1):
        for label, name in ((0, "imdb_wiki"), (1, source)):
            for i in range(4):
                rows.append(dict(image_id=f"mock/{name}/{group}/{i}", generator=name,
                                 label=label, fold_group=group,
                                 person_cluster=f"{group}/{label}/{i // 2}", identity=f"id/{i // 2}"))
    main = pd.DataFrame(rows)
    folds = pd.DataFrame([dict(fold=f, fold_group=g,
                              role="test" if g == f else "val" if g == f % 6 + 1 else "train")
                          for f in range(1, 7) for g in range(1, 7)])
    ffhq = {name: pd.DataFrame({"image_id": [f"mock/ffhq/{name}/{i}" for i in range(4)]})
            for name in ("dev", "prereg")}
    heads = ("local_head",) if local else ("orig_head", "fourier", "link_head", "balanced_head")
    scores = []
    shifts = {"orig": 0., "png244": 0., "jpeg244": -1., "png112": 1.}
    for fold in ([5] if dev else [1, 2, 3, 4]):
        group = 6 if dev else fold
        images = main[main.fold_group == group]
        for head in heads:
            for row in images.itertuples():
                for variant in shifts:
                    # Nontrivial ordering and ties, with identical heads to test pairing.
                    value = int(row.image_id.rsplit("/", 1)[1]) / 2 + row.label + shifts[variant]
                    scores.append((row.image_id, variant, head, fold, value))
            for i, image_id in enumerate(ffhq["dev" if dev else "prereg"].image_id):
                for variant in ("png244", "jpeg244", "png112"):
                    scores.append((image_id, variant, head, fold, i / 2 + shifts[variant]))
    scores = pd.DataFrame(scores, columns=["image_id", "variant", "head", "fold", "logit"])
    return scores, main, folds, ffhq


def analyze(local=False, dev=False, **kwargs):
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design(local=local, dev=dev)
    return analyze_scores(scores, main, folds, ffhq, mode="dev" if dev else "official",
                          head_set="local" if local else "main", replicates=12, **kwargs)


def test_weighted_auc_counts_ties_and_cluster_multiplicity():
    from src.swaptest.stats import AUROCKernel
    real, fake = np.array([0., 1., 2.]), np.array([1., 2., 3.])
    wr, wf = np.array([2, 1, 3]), np.array([1, 3, 2])
    r, f = np.repeat(real, wr), np.repeat(fake, wf)
    expected = roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f])
    assert AUROCKernel(real, fake)(wr, wf) == pytest.approx(expected)
    assert AUROCKernel(np.ones(2), np.ones(3))(np.ones(2), np.ones(3)) == 0.5


def test_cluster_draw_keeps_every_member_and_resamples_clusters():
    from src.swaptest.stats import cluster_weights
    draws = [cluster_weights(np.array(["a", "a", "b", "c"]), np.random.default_rng(seed))
             for seed in range(20)]
    assert all(w[0] == w[1] for w in draws)
    assert all(w[0] + w[2] + w[3] == 3 for w in draws)
    assert any(w.sum() != 4 for w in draws)  # cluster sizes are not forced to image counts


def test_main_outputs_160_rows_with_merge_contract_and_known_cells():
    result = analyze()
    assert list(result.cells.columns) == ["head", "factor", "cell", "fake_source", "real_source",
                                        "fold_group", "auroc", "ci_low", "ci_high", "n_real", "n_fake"]
    assert len(result.cells) == 160
    assert len(result.cells[result.cells.factor == "jpeg"]) == 32
    cell = result.cells.query("head == 'orig_head' and factor == 'jpeg' and cell == 'benchmark' and fold_group == 1")
    assert cell.auroc.item() == 1.0
    assert cell.n_real.item() == cell.n_fake.item() == 4
    # Same R and F effects: benchmark AUC 1, reversed AUC 0.5, gap 0.5.
    q = result.quantities.query("head == 'orig_head' and factor == 'jpeg' and real_source == 'ffhq' and fold_group == 1")
    vals = q.set_index("quantity").estimate
    assert vals["swap_gap"] == pytest.approx(0.5)
    assert vals["real_side"] + (vals["fake_side_xR"] + vals["fake_side_xF"]) / 2 == pytest.approx(vals["swap_gap"])


def test_local_is_separate_48_rows_and_never_confirmatory():
    result = analyze(local=True)
    assert len(result.cells) == 48
    assert set(result.cells["head"]) == {"local_head"}
    assert result.intervention.empty
    assert set(result.quantities["decision"]) == {"exploratory"}


def test_dev_only_uses_group6_and_has_no_confirmatory_decisions():
    result = analyze(dev=True)
    assert len(result.cells) == 40
    assert set(result.cells.fold_group) == {6}
    assert set(result.quantities.decision) == {"development_only"}


def test_bootstrap_pairs_heads_and_ffhq_across_folds_and_is_order_independent():
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design()
    a = analyze_scores(scores, main, folds, ffhq, replicates=20, mode="official")
    b = analyze_scores(scores.sample(frac=1, random_state=9), main.sample(frac=1, random_state=3),
                       folds, ffhq, replicates=20, mode="official")
    pd.testing.assert_frame_equal(a.cells, b.cells)
    pd.testing.assert_frame_equal(a.quantities, b.quantities)
    # Constant fake logits make four FFHQ-vs-fake cells identical only if the FFHQ
    # resample is shared across folds. This catches independently drawn FFHQ samples.
    scores.loc[scores.image_id.isin(main.loc[main.label == 1, "image_id"]), "logit"] = 1.
    result = analyze_scores(scores, main, folds, ffhq, replicates=20, mode="official")
    positions = result.cells.index[(result.cells["head"] == "orig_head") &
                                  (result.cells.factor == "jpeg") & (result.cells.cell == "same_F")]
    assert np.ptp(result.cell_draws[:, positions[0]]) > 0
    assert np.array_equal(result.cell_draws[:, positions],
                          np.repeat(result.cell_draws[:, positions[:1]], 4, axis=1))
    # Identical intervention heads have exactly zero paired deltas, including CIs.
    assert (result.intervention[["estimate", "ci95_low", "ci95_high"]] == 0).all().all()


def test_sensitivity_omits_group4_and_filters_both_classes_without_refitting():
    result = analyze(excluded_ids={"mock/imdb_wiki/1/0", "mock/commercial_tools/1/0"}, omit_inpainting=True)
    assert len(result.cells) == 120
    assert set(result.cells.fold_group) == {1, 2, 3}
    c = result.cells.query("fold_group == 1 and real_source == 'imdb_wiki'")
    assert set(c.n_real) == set(c.n_fake) == {3}
    summary = result.quantities.query("fold_group == 0")
    assert set(summary.n_groups) == {3}


@pytest.mark.parametrize("damage", ["unknown", "missing", "duplicate", "nan", "fractional_fold", "head", "empty_key"])
def test_invalid_inputs_fail_instead_of_producing_plausible_metrics(damage):
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design()
    if damage == "unknown":
        scores.loc[0, "image_id"] = "not-in-any-manifest"
    elif damage == "missing":
        scores = scores.drop(index=scores.query("variant == 'png112'").index[0])
    elif damage == "duplicate":
        scores = pd.concat([scores, scores.iloc[:1]], ignore_index=True)
    elif damage == "nan":
        scores.loc[0, "logit"] = np.nan
    elif damage == "fractional_fold":
        scores["fold"] = scores["fold"].astype(float)
        scores.loc[0, "fold"] = 1.5
    elif damage == "head":
        scores.loc[0, "head"] = "local_head"
    else:
        main.loc[0, "person_cluster"] = ""
    with pytest.raises(ValueError):
        analyze_scores(scores, main, folds, ffhq, mode="official", replicates=2)


def test_dev_embargo_rejects_test_rows_even_when_their_scores_are_not_used():
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design(dev=True)
    row = scores.iloc[:1].copy()
    row["image_id"] = "mock/DCFace/5/0"  # fold 5 test, never permitted in dev
    with pytest.raises(ValueError, match="development"):
        analyze_scores(pd.concat([scores, row]), main, folds, ffhq, mode="dev", replicates=2)


@pytest.mark.parametrize("values, want", [
    ((.05, .001, .09, .01, .08, 3, 1, 4), "relies"),
    ((-.05, -.09, -.001, -.08, -.01, 1, 3, 4), "reverse"),
    ((0., -.04, .04, -.049, .049, 2, 2, 4), "small_net_difference"),
    ((0., -.06, .06, -.05, .049, 2, 2, 4), "inconclusive"),
    ((.1, .01, .2, .02, .18, 2, 2, 4), "inconclusive"),
])
def test_preregistered_decision_boundaries(values, want):
    from src.swaptest.stats import classify_effect
    assert classify_effect(*values) == want


def test_fourier_control_also_qualifies_imdb_replication_and_intervention_heads_are_descriptive():
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design()
    # Identical variant scores: both original and control have exactly zero gaps.
    scores["logit"] = scores.image_id.str.rsplit("/", n=1).str[-1].astype(float)
    result = analyze_scores(scores, main, folds, ffhq, mode="official", replicates=4)
    row = result.quantities.query("head == 'orig_head' and factor == 'size' and real_source == 'imdb_wiki' and fold_group == 0 and quantity == 'swap_gap'")
    assert row.decision.item() == "descriptive_small_net_difference"
    intervention_heads = result.quantities[result.quantities["head"].isin(["link_head", "balanced_head"])]
    assert set(intervention_heads.decision) == {"descriptive"}


def test_aggregate_gap_weights_groups_equally_even_when_fake_counts_differ():
    from src.swaptest.stats import analyze_scores
    scores, main, folds, ffhq = design()
    removed = {"mock/commercial_tools/1/2", "mock/commercial_tools/1/3"}
    scores = scores.loc[~scores.image_id.isin(removed)].copy()
    main = main.loc[~main.image_id.isin(removed)]
    scores["logit"] = 0.
    first = scores.image_id.str.startswith("mock/commercial_tools/")
    scores.loc[first & (scores.variant == "png244"), "logit"] = 10.
    scores.loc[first & (scores.variant == "jpeg244"), "logit"] = -10.
    result = analyze_scores(scores, main, folds, ffhq, mode="official", replicates=4)
    row = result.quantities.query("head == 'orig_head' and factor == 'jpeg' and real_source == 'ffhq' and fold_group == 0 and quantity == 'swap_gap'")
    assert row.estimate.item() == .25  # four fixed groups; pooled images give 1/7


def test_intervention_reduction_does_not_reward_a_larger_reversed_gap():
    from src.swaptest.stats import intervention_quantities
    link = np.array([[.7, .7, .74, .66]])  # +.08
    balanced = np.array([[.7, .7, .64, .76]])  # -.12, larger absolute sensitivity
    q = intervention_quantities(link, balanced)
    assert q["sensitivity_reduction"][0] == pytest.approx(-.04)
    assert q["detection_retention"][0] == 0.
