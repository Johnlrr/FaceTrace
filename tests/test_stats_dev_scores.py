"""Development export tests use invented IDs and tiny, CPU-only feature arrays."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.swaptest import heads as H, operating as OP, variants as V
from src.swaptest.scores import COLUMNS, annotate
from src.swaptest.stats import analyze_scores

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exporter():
    path = ROOT / "scripts/stats_dev_scores.py"
    assert path.is_file(), "development score exporter is missing"
    return load(path)


def fixtures(tmp_path):
    main, folds, ffhq = load(ROOT / "tests/test_swaptest_operating.py")._synthetic_manifests()
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for name, table in {"aiface_main": main, "folds": folds,
                        **{f"ffhq_{k}": v for k, v in ffhq.items()}}.items():
        table.to_csv(manifests / f"{name}.csv", index=False)
    rng = np.random.default_rng(29)
    for directory, index in (
        (tmp_path / "features", V.extraction_jobs(V.extraction_plan(main, ffhq))),
        (tmp_path / "trial", V.dev_trial_jobs(main)),
    ):
        directory.mkdir()
        index = index.sample(frac=1, random_state=8).reset_index(drop=True)
        index.assign(row=np.arange(len(index))).to_csv(directory / "index.csv.gz", index=False)
        for name, width in (("cls", 8), ("fourier", 4)):
            values = (rng.normal(size=(len(index), width)) + index.label.to_numpy()[:, None]).astype("float32")
            # Neither test group 5 nor preregistered FFHQ features may reach a fit/logit.
            forbidden = index.image_id.str.startswith(("real/5/", "fake/5/", "Real__FFHQ/prereg"))
            values[forbidden] = np.nan
            np.save(directory / f"{name}.npy", values)
    return manifests, main, folds, ffhq


def run(tmp_path, manifests, **kwargs):
    return exporter().run(features_dir=tmp_path / "features", trial_dir=tmp_path / "trial",
                          manifests_dir=manifests, out_dir=tmp_path / "export",
                          synthetic=True, **kwargs)


def test_export_fits_only_fold5_and_merges_into_40_by_14(tmp_path):
    manifests, main, folds, ffhq = fixtures(tmp_path)
    report = run(tmp_path, manifests)
    scores = pd.read_csv(tmp_path / "export/scores.csv")
    assert tuple(scores.columns) == COLUMNS
    assert len(scores) == 172  # 8 group-6 images x 3 variants x 4 heads + 5 FFHQ x 3 x 4 + 4 x 4 JPEG
    ann = annotate(scores, main, folds)
    assert set(ann.fold) == {5}
    assert set(ann.role) == {"val", "ffhq"}
    assert set(ann.loc[ann.role == "val", "fold_group"]) == {6}
    assert not scores.image_id.str.contains("prereg").any()
    fits = pd.read_csv(tmp_path / "export/fits.csv")
    assert len(fits) == 4 and set(fits.fold) == {5} and fits.converged.all()
    assert report["synthetic_only"] is True
    assert report["score_check"]["include_dev_trial_jpeg"] is True
    assert report["trial_rows"] == 4
    assert report["outputs"]["scores.csv"]["rows"] == 172
    assert len(report["inputs"]["trial"]["cls.npy"]["sha256"]) == 64
    assert json.loads((tmp_path / "export/result.json").read_text(encoding="utf-8")) == report
    stats = analyze_scores(scores, main, folds, ffhq, mode="dev", replicates=2)
    op = OP.compute_swap_operating(ann, OP.compute_thresholds(ann, folds), mode="dev")
    merged = OP.merge_swap_tables(stats.cells, op)
    assert merged.shape == (40, 14)
    # Independent consumer mapping: the shuffled trial's row for this image is used.
    index = pd.read_csv(tmp_path / "features/index.csv.gz", keep_default_na=False)
    store = H.FeatureStore(np.load(tmp_path / "features/cls.npy"),
                           np.load(tmp_path / "features/fourier.npy"), index, main, ffhq)
    fitted = H.fit_fold(5, main, folds, store)
    trial = pd.read_csv(tmp_path / "trial/index.csv.gz")
    for head, kind in H.FEATURE_OF_HEAD.items():
        values = np.load(tmp_path / f"trial/{kind}.npy").astype(float)
        expected = fitted[head].logit(values)
        got = scores.query("head == @head and variant == 'jpeg244'").set_index("image_id")
        np.testing.assert_allclose(got.loc[trial.image_id, "logit"], expected, atol=1e-10)


@pytest.mark.parametrize("change", ["missing", "duplicate", "forbidden", "wrong_variant", "nan", "row_index"])
def test_bad_trial_is_rejected_before_fitting_or_writing(tmp_path, monkeypatch, change):
    manifests, *_ = fixtures(tmp_path)
    path = tmp_path / "trial/index.csv.gz"
    index = pd.read_csv(path, keep_default_na=False)
    if change == "missing":
        index = index.iloc[:-1]
    elif change == "duplicate":
        index.loc[1, "image_id"] = index.loc[0, "image_id"]
    elif change == "forbidden":
        index.loc[0, "image_id"] = "fake/5/0"
    elif change == "wrong_variant":
        index.loc[0, "variant"] = "png244"
    elif change == "row_index":
        index.loc[0, "row"] = 999
    elif change == "nan":
        values = np.load(tmp_path / "trial/cls.npy")
        values[0, 0] = np.nan
        np.save(tmp_path / "trial/cls.npy", values)
    index.to_csv(path, index=False)
    module = exporter()
    def no_fit(*args, **kwargs):
        pytest.fail("invalid trial reached model fitting")
    monkeypatch.setattr(module, "fit_fold", no_fit)
    with pytest.raises((ValueError, SystemExit), match="trial|finite|index"):
        module.run(features_dir=tmp_path / "features", trial_dir=tmp_path / "trial",
                   manifests_dir=manifests, out_dir=tmp_path / "export", synthetic=True)
    assert not (tmp_path / "export").exists()


def test_real_mode_rejects_unregistered_inputs_and_synthetic_cannot_use_real_ids(tmp_path):
    manifests, *_ = fixtures(tmp_path)
    module = exporter()
    with pytest.raises(SystemExit, match="SHA-256|sha256"):
        module.run(features_dir=tmp_path / "features", trial_dir=tmp_path / "trial",
                   manifests_dir=manifests, out_dir=tmp_path / "export")
    real = pd.read_csv(ROOT / "manifests/aiface_main.csv", nrows=1).image_id.iloc[0]
    main = pd.read_csv(manifests / "aiface_main.csv")
    main.loc[0, "image_id"] = real
    main.to_csv(manifests / "aiface_main.csv", index=False)
    with pytest.raises(SystemExit, match="registered"):
        run(tmp_path, manifests)


def test_output_reuse_and_results_destination_are_refused(tmp_path):
    manifests, *_ = fixtures(tmp_path)
    out = tmp_path / "export"
    out.mkdir()
    (out / "scores.csv").write_text("keep me", encoding="utf-8")
    with pytest.raises(SystemExit, match="exist|empty"):
        run(tmp_path, manifests)
    assert (out / "scores.csv").read_text(encoding="utf-8") == "keep me"
    with pytest.raises(SystemExit, match="results"):
        exporter().run(features_dir=tmp_path / "features", trial_dir=tmp_path / "trial",
                       manifests_dir=manifests, out_dir=ROOT / "results/swap/must_not_exist", synthetic=True)


def test_cli_has_no_official_mode(tmp_path):
    module = exporter()
    result = subprocess.run([sys.executable, module.__file__, "--mode", "official"],
                            text=True, capture_output=True)
    assert result.returncode == 2
    assert "usage:" in result.stderr


def test_export_rechecks_destination_after_fitting_to_preserve_a_rival_run(tmp_path, monkeypatch):
    manifests, *_ = fixtures(tmp_path)
    module = exporter()
    fit = module.fit_fold
    def fit_with_rival(*args, **kwargs):
        fitted = fit(*args, **kwargs)
        out = tmp_path / "export"
        out.mkdir()
        (out / "scores.csv").write_text("rival output", encoding="utf-8")
        return fitted
    monkeypatch.setattr(module, "fit_fold", fit_with_rival)
    with pytest.raises(SystemExit, match="exist|preserv|empty"):
        module.run(features_dir=tmp_path / "features", trial_dir=tmp_path / "trial",
                   manifests_dir=manifests, out_dir=tmp_path / "export", synthetic=True)
    assert (tmp_path / "export/scores.csv").read_text(encoding="utf-8") == "rival output"
