# FaceTrace v2 Reproducibility Guide

This guide documents the end-to-end procedure for reproducing the statistical tables, operating-point evaluation, figures, and LaTeX number macros for the FaceTrace v2 full paper (WISTP 2027, LNCS, 16 pages). FaceTrace v2 evaluates whether a frozen DINOv3 backbone trained for AI-generated face detection relies on facial cues or file-storage artifacts using a same-image storage-format swap test (JPEG compression and resolution) and training-time interventions. Every commit hash, file path, SHA-256 digest, hardware specification, and runtime below is taken directly from repository records (`PREREGISTRATION.md`, `results/`, and `runs/experiments/`).

---

## 1. Scope, Reproduction Routes, and Locked Milestones

Two reproduction routes are supported:

- **Route A (CPU-only, no GPU or raw images required):** Recompute all primary swap and intervention statistics (with paired bootstrap resampling over `person_cluster`), sensitivity analyses, operating-point evaluation, merged tables, figures, and LaTeX macros directly from the two archived score files (`scores.csv` and `scores_local.csv`).
- **Route B (full end-to-end from raw images and DINOv3):** Re-run dataset auditing and packaging, offline GPU feature extraction (frozen DINOv3 backbone, Fourier baseline, and exploratory Local head) on Kaggle, offline CPU logistic-regression fitting and scoring on Kaggle, and then continue with Route A.

| Milestone | Timestamp (UTC+7) | Commit | Locked Scope / Record |
|---|---|---|---|
| Stage 1 preregistration freeze | 2026-12-04 16:26 | `6a161f8` | Froze experimental design, data manifests, metrics, and decision rules in `PREREGISTRATION.md`. Submitted embargoed OSF Secondary Data Preregistration `fb4kx` at 2026-12-04 21:25 (anonymized protocol `osf/protocol_anon.md` at commit `61638f2`). |
| Stage 2 preregistration freeze | 2026-12-05 22:51 | `ddbcd7c` | Froze `PREREGISTRATION.md`, Section 9 (Stage 2 preregistration freeze: image-processing, feature-extraction, fitting/scoring, statistical, and operating-point scripts, plus technical checks on the development fold). |
| Post-freeze record & official scoring | 2026-12-05 22:52 | `7024fdc` | Logged PR #7 in `PREREGISTRATION.md`, Section 12 (post-freeze change log); added new files only without modifying any locked analysis script. Commit used for the single official scoring run (`exp_0010`, `scores.csv`). |
| Official primary statistics | 2026-12-05 23:41 | `bc878eb` | Merged PR #9: primary statistics, sensitivity analyses, and presentation figures/tables under `results/swap/`. |
| Official operating points & Local head | 2026-12-06 01:43 | `cf1aaa5` | Added canonical operating-point outputs (`results/swap/operating_cells.csv`, `thresholds.csv`, `score_shifts.csv`, `validation_report.json`) and exploratory Local head statistics (`results/local/stats/`). |
| Canonical merged table | 2026-12-06 09:21 | `7956b2b` | Generated `results/swap/swap_cells.csv` (160 cells x 14 columns) via `scripts/operating_merge.py` and documented canonical file paths in `results/swap/README.md`. |
| Paper skeleton & task checklist | 2026-12-06 09:26 | `e364569` | Added LNCS manuscript template in `paper/` and drafting checklist in `paper/TODO.md`. |

---

## 2. Software and Hardware Environments

### Local Setup

Create a Python virtual environment (Python 3.11–3.13 recommended) and install the core dependencies, Kaggle orchestration tools, and `pytest`:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r tools/requirements.txt pytest
```

Compiling the LNCS manuscript (`paper/main.tex`) requires a standard TeX distribution with `pdflatex` and `latexmk` (TeX Live or MacTeX) and the `llncs` class files.

Run the full local unit test suite (offline; requires no raw images or Kaggle credentials):

```bash
.venv/bin/python -B -m pytest -p no:cacheprovider -q
```

### Recorded Runtime Environments for Official Runs

| Environment | Recorded Package Versions | Provenance Record |
|---|---|---|
| Kaggle GPU — NVIDIA RTX PRO 6000 Blackwell Server Edition (48 CPU cores), feature extraction | Python 3.13.16, Pillow 13.0.0, libjpeg 6.2, zlib 1.3, torch 2.11.0+cu130, transformers 5.20.2 | `PREREGISTRATION.md`, Section 9 (Stage 2 freeze); `runs/experiments/exp_0007` |
| Kaggle CPU (4 cores), official fitting, scoring, and primary statistics | Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1 | `results/swap/input_provenance.json`; `results/swap/stats_report.json` |
| Local workstation, exploratory Local head statistics | Python 3.11.15, numpy 2.4.6, pandas 3.0.5 | `results/local/stats/stats_report.json` |

---

## 3. Data Licenses, Model Weights, and Manifest SHA-256 Digests

### Licensing and Privacy Requirements

- **AI-Face:** Licensed under **CC BY-NC-ND 4.0**; do not redistribute the image dataset publicly.
- **IMDB-WIKI:** Restricted to academic research use only.
- **FFHQ:** Used exclusively as a held-out real-face control set (`manifests/ffhq_dev.csv`: 300 development images; `manifests/ffhq_prereg.csv`: 1,000 preregistered images); never used for training.
- **DINOv3 (gated model):** `facebook/dinov3-vitb16-pretrain-lvd1689m`, revision `5931719e67bbdb9737e363e781fb0c67687896bc`, with `model.safetensors` SHA-256:
  `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`.
  Download the weights locally using an authorized Hugging Face token and upload them as a **private** Kaggle dataset. Never embed Hugging Face or Kaggle tokens in source code or kernels.
- **Private Kaggle artifacts only:** Every Kaggle dataset and kernel MUST remain **private**. Never pass `-u` or `--public` when creating or updating Kaggle datasets.

### Manifest SHA-256 Verification (Normalized LF Line Endings)

Verify all manifest digests from the repository root:

```bash
shasum -a 256 manifests/*.csv
```

| Manifest File | SHA-256 (LF-normalized) | Role |
|---|---|---|
| `manifests/aiface_main.csv` | `4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d` | Main AI-Face manifest with `person_cluster` column |
| `manifests/folds.csv` | `7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053` | Six-fold generator-group split |
| `manifests/ffhq_dev.csv` | `6842bf306550731ae8eba01ae3ec2c9548b7e3279ce4447776725fb108ecce84` | 300 development FFHQ images (used on fold 5 only) |
| `manifests/ffhq_prereg.csv` | `342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e` | 1,000 preregistered FFHQ images (scored only after Stage 2 freeze) |
| `manifests/aiface_pilot_v1.csv` | `68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378` | Pilot v1 overlap list excluded in sensitivity analyses |
| `manifests/aiface_balanced.csv` | `8bbc8fe96621bace765014dc0992c9f279f51b6f8a8df8163f323d1f8db602ad` | Size-balanced training intervention manifest |
| `manifests/aiface_jpeg_only.csv` | `6607207063236a1c9b842b784bc46dbac0548c05f260f6e9594f7bde8638760d` | JPEG-only subset manifest |

Note: If Git checks out files with CRLF line endings on Windows, the analysis scripts normalize CRLF to LF before comparing digests against the preregistered hashes and record `crlf_checkout` in `stats_report.json`.

---

## 4. Route A — Reproducing Tables, Statistics, and Macros from Saved Scores (CPU-Only)

Route A completes in a few minutes on a standard CPU without raw images or DINOv3 weights.

### Step A1: Verify Input Score File Digests

Fetch `scores.csv` from Kaggle kernel `dinhbaobao/facetrace-score` (version 1, `exp_0010`) and `scores_local.csv` from `nguyentrann0703/facetrace-local-score` (version 1, `exp_local_0001`), then verify their SHA-256 digests:

| Score File | Data Rows | Expected SHA-256 |
|---|---|---|
| `scores.csv` (4 primary heads x 6 folds) | `1,241,568` | `019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e` |
| `scores_local.csv` (exploratory Local head, `topk32`) | `310,392` | `eb025671c81d1738cfbcd780e97ff3951c42d1d57779c41afabe414659ecef85` |

### Step A2: Re-run Analysis Scripts into an Isolated Directory

Write reproduced outputs to a separate working directory (for example, `.work/repro/`) so committed files under `results/` and `paper/` remain untouched:

```bash
PY=".venv/bin/python -B"
SCORES="/path/to/scores.csv"
SCORES_LOCAL="/path/to/scores_local.csv"
OUT=".work/repro"

# 1. Primary swap/intervention statistics and sensitivity rows (2,000 paired bootstrap resamples over person_cluster, seed 2026)
$PY scripts/stats_swap.py --mode official --scores "$SCORES" --out-dir "$OUT/stats"

# 2. Operating-point evaluation: thresholds (5% val BPCER), 160-cell APCER/BPCER, score shifts, and decision flips
$PY scripts/operating_eval.py --mode official --scores "$SCORES" --out-dir "$OUT/operating"

# 3. Merge into the canonical 160-cell x 14-column table (swap_cells.csv)
$PY scripts/operating_merge.py \
    --stats "$OUT/stats/stats_cells.csv" \
    --operating "$OUT/operating/operating_cells.csv" \
    --out "$OUT/swap_cells.csv" \
    --report "$OUT/merge_report.json"

# 4. Render publication figures and tables from saved statistics
$PY scripts/stats_render.py \
    --stats-dir "$OUT/stats" \
    --operating-dir "$OUT/operating" \
    --out-dir "$OUT/figures"

# 5. Exploratory Local head statistics
$PY scripts/stats_swap.py --mode official --head-set local \
    --scores "$SCORES_LOCAL" --out-dir "$OUT/local_stats"

# 6. Regenerate LaTeX operating-point macros into the isolated output directory and verify
$PY scripts/operating_macros.py --results-dir results/swap --out "$OUT/operating.tex"
$PY scripts/operating_macros.py --results-dir results/swap --out "$OUT/operating.tex" --check
diff -u paper/numbers/operating.tex "$OUT/operating.tex"
```

### Step A3: Verify Canonical Output SHA-256 Digests

Compare reproduced outputs against the canonical files committed in `results/`:

| Canonical File | Data Rows | Expected SHA-256 |
|---|---|---|
| `results/swap/swap_cells.csv` | `160` | `74cf5c396387944b08cdf2940bf80ba20e774db49a392be574b0b8c9cc4b4404` |
| `results/swap/stats_cells.csv` | `160` | `c591f5d38dfe68c0c3a440c9fbbc71003c9a33e21dfa102e2564ada1ed3a38ba` |
| `results/swap/swap_quantities.csv` | `300` | `39d5ed37d514938e445ff56695f768cf405626dfa89636df8d0c80928be0c746` |
| `results/swap/intervention_quantities.csv` | `20` | `675038b63853d18185a123904433b3fbcaab2a6105cad4ef411b72b929a7cf1c` |
| `results/swap/stats_cells_sensitivity.csv` | `120` | `8ede832ef2cec27a07c4ce7d71447362322fce4fe83da2a206a316a0f27247f9` |
| `results/swap/swap_quantities_sensitivity.csv` | `240` | `7af23280bd50fd0e814aa0d9c46d59832767e530e0aa8de6643af859a9510850` |
| `results/swap/intervention_quantities_sensitivity.csv` | `16` | `c136824f8d9229d453c45e8e3fa7aad07acde6b236a700c66f713f349ff3e95f` |
| `results/swap/operating_cells.csv` | `160` | `dd7ffdf41e8088374340ae78ea731a4144eab9a06bad42f46c9f0c4fde186c62` |
| `results/swap/thresholds.csv` | `24` | `48351c26107453084c89a985e9b2231667ff1657f0c5a76a5d2728850adde7ec` |
| `results/swap/score_shifts.csv` | `64` | `ee742680434daa606e491dd7062d5ab53300c4f7b9a0b502eca3562ca2c4b898` |
| `results/local/stats/stats_cells.csv` | `48` | `df123cb0d6364735e5b58de3b65aaae7a067d26f3d008c1c7c4502ae29a17004` |
| `results/local/stats/swap_quantities.csv` | `90` | `f2fb511b5ac191d27a46ae4ab558f413e61fa1e3e013032e9d2ce2cacd5274ed` |
| `results/local/stats/stats_cells_sensitivity.csv` | `36` | `fbd5ae4269886a294260194420053ed0c095cfdcd762ab33ce365fe3104527a5` |
| `results/local/stats/swap_quantities_sensitivity.csv` | `72` | `22a4471818c04a3a717e1d92fd1450fe14efbf8daac48d437d2cb160d044dca1` |

Confirm that the isolated LaTeX macro file matches the committed file byte-for-byte (`diff -u paper/numbers/operating.tex "$OUT/operating.tex"` exits `0` with empty output) and that `$PY scripts/operating_macros.py --results-dir results/swap --out "$OUT/operating.tex" --check` exits `0`.

### Canonical vs. Non-Canonical Output Paths and Floating-Point Tolerance

Cite **only** the canonical outputs listed above (plus `results/swap/validation_report.json` and the exploratory outputs in `results/local/stats/`), as specified in `results/swap/README.md`:

- **Do NOT cite duplicate copies:**
  - `results/swap/presentation_operating/`: an auxiliary operating-point run bundled with figure rendering. Compared with the canonical files in `results/swap/`, `operating_cells.csv` is byte-identical, while `thresholds.csv` and `score_shifts.csv` differ by at most `4e-15` due to IEEE-754 float64 rounding.
  - `results/swap/figures/swap_cells.csv`: a byte-identical duplicate of `results/swap/swap_cells.csv` (`74cf5c39...`).
- **Independent local verification:** Re-running primary statistics, operating-point evaluation, and the table merge locally from the same `scores.csv` yields byte-identical outputs. Re-fitting and re-scoring the exploratory Local head locally from `exp_0009`'s `local.npy` under a different BLAS library preserves every decision label with a maximum numerical deviation of `1.7e-5`.

---

## 5. Route B — Full End-to-End Reproduction from Raw Images and DINOv3 (Private/Offline Kaggle)

Route every Kaggle operation through `python -m tools.kaggle`, which handles multi-account selection, identity verification, output validation, and run logging under `runs/`.

### Compute Allocation and RTX PRO 6000 Offline Configuration

- Run CPU workloads exceeding 10 minutes on **Kaggle CPU** (`enable_gpu: false`).
- Run heavy GPU feature extraction on **Kaggle RTX PRO 6000** using the required offline configuration:
  - `enable_gpu: true`, `enable_internet: false`, `machine_shape: NvidiaRtxPro6000`;
  - `competition_sources: [generalist-gaming-agent]` (each executing account must accept the competition rules once on the Kaggle website);
  - `expected_hardware_contains: "RTX PRO 6000"`;
  - Attach repository code, manifests, image archives, and DINOv3 weights strictly as **private** offline inputs.

### Execution Order and Measured Runtimes

| Step | `kaggle_jobs/` Package | Official Run Record & Kernel | Commit | Hardware | Measured Runtime |
|---|---|---|---|---|---|
| 1 | `data_deepfakeface/`, `data_artifact/`, `data_ffhq/`, `data_read_check/` | `exp_0001`–`exp_0006` (packaging, metadata audit, image readability checks; `exp_0004` failed and was superseded by `exp_0005`/`exp_0006`) | `ea1f92d`..`2f071d0` | Kaggle CPU | `253.4 s` (`exp_0001`) to `3,756.7 s` (`exp_0002`, from `stdout.log`); `exp_0003`: `2,573.1 s`, `exp_0005`: `1,124.2 s`, `exp_0006`: `868.4 s` |
| 2 | `model_extract/` (primary branch) | `exp_0007` (`dinhbaobao/facetrace-extract` v1) — `122,290` pairs (`cls.npy`, `fourier.npy`, `index.csv.gz`) | `84ab1af` | RTX PRO 6000 (48 CPU, offline) | `119.9 s` total (`117.6 s` GPU) |
| 3 | `model_extract/` (STARGAN JPEG dev trial) | `exp_0008` (`dinhbaobao/facetrace-extract-dev-trial` v1) — `2,000` group-6 STARGAN images | `f800c9f` | RTX PRO 6000 (48 CPU, offline) | `11.3 s` total (`6.0 s` GPU) |
| 4 | `model_extract/` (exploratory Local branch) | `exp_0009` (`dinhbaobao/facetrace-extract-local` v1) — pooled patch features (`local.npy`, `index.csv.gz`) | `8cdd448` | RTX PRO 6000 (48 CPU, offline) | `134.2 s` total (`131.8 s` GPU) |
| 5 | `model_score/` (official 4 heads x 6 folds) | `exp_0010` (`dinhbaobao/facetrace-score` v1) — 24 logistic-regression fits (`C=1`, `lbfgs`, `tol=1e-8`, `max_iter=10000`) | `7024fdc` | Kaggle CPU (4 cores, offline) | `589.5 s` fit + `14.3 s` score (~10 min) |
| 6 | `local_select/` and `local_score/` (exploratory Local) | Selected `topk32` on fold 5 + `ffhq_dev.csv`; official scoring in `exp_local_0001` (`nguyentrann0703/facetrace-local-score` v1) | `930594e` | Kaggle CPU (4 cores, offline) | `95.89 s` total (`70.24 s` fit + `4.46 s` score) |
| 7 | `stats_official/` (primary statistics + figures) | `linh_stats_official_20261205_01` (`ntklinhfitus/facetrace-stats-official` v1) | `29762c3` | Kaggle CPU (4 cores, offline) | `275.7 s` total (`104.3 s` for `stats_swap.py`) |

### Locked Intermediate Feature SHA-256 Digests

- From `exp_0007` (`dinhbaobao/facetrace-extract` v1):
  - `cls.npy`: `4b2486fc865183a39f4a450db21fe36b9384122bdc4db800a492a5b28febfdab`
  - `fourier.npy`: `96ffd64030e5057679b731c4148632e4e6e85214f7db428cb19374780643accc`
  - `index.csv.gz`: `cfb10275964bb780edf5dab36cc582f83adf58c29a65e251d51d90a649a7a033`
- From `exp_0009` (`dinhbaobao/facetrace-extract-local` v1):
  - `local.npy`: `ac2de92f9b7506e29d6f748f121a5039d6ca7f6426036a2125e190b086ed8180`
  - `index.csv.gz`: `ca807dff0d9dfc6767866e128830786618427b26e39b83f8b013d9f02cce7fbb`

Run a Kaggle job through the harness (validate with `--kind smoke` first; commit all source changes before running `--kind experiment`):

```bash
.venv/bin/python -m tools.kaggle kernel run --account auto --kind experiment \
    --config kaggle_jobs/model_score/kernel.yaml --source kaggle_jobs/model_score
```

---

## 6. Paper Compilation and WISTP 2027 Double-Blind Anonymization Checklist

### Verify Macros and Compile the PDF

```bash
# Confirm paper/numbers/operating.tex is synchronized with results/swap/
.venv/bin/python -B scripts/operating_macros.py --check

# Compile the LNCS manuscript (8-page limit)
cd paper && latexmk -pdf main.tex
```

### Double-Blind Submission Checklist

Before uploading the PDF to EDAS (submission deadline: 2026-12-09 23:59 AoE), verify every item below:

1. **Author and affiliation fields:** Keep `\author{Anonymous Authors}`, `\authorrunning{Anonymous}`, and `\institute{Anonymous Institution}` in `paper/main.tex`; set `\todofalse` and strip all internal drafting comments containing author names.
2. **Handles and local filesystem paths:** Search `paper/` to confirm no GitHub/Kaggle usernames, personal branch names, or local machine paths (`/Users/...`, `C:\...`) remain.
3. **OSF preregistration link:** Include only the **anonymized view-only link** for embargoed OSF record `fb4kx`; never include the public URL that exposes contributor names.
4. **Code repository link (if included):** Point only to an anonymized archive stripped of Git commit history, account identifiers, and private configuration files.
5. **PDF metadata and figure assets:** Inspect `Author`/`Creator` fields in the compiled PDF and check embedded text inside every PDF/PNG figure under `results/swap/figures/`.
6. **WISTP 2027 CFP compliance:** Verify that every reported number is sourced from generated macros under `paper/numbers/`, every citation in `paper/references.bib` is accurate, and any required venue disclosures are included.

---

## 7. Quick Reference for `\op` Macros in `paper/numbers/operating.tex`

`paper/numbers/operating.tex` is auto-generated by `scripts/operating_macros.py` and defines `2,126` deterministic macros. Every macro name starts with `\op` and uses ASCII letters only (`[A-Za-z]`, with no digits or underscores) for full LaTeX compatibility. All averages and rounding use exact decimal arithmetic (`Decimal` with `ROUND_HALF_EVEN`) to eliminate binary floating-point artifacts: aggregate rates and shifts are equal-weight macro means across generator groups 1–4, whereas integer counts (`NFlip*`, `NTotal`) are pooled sums across groups 1–4.

### Numeric Formatting Suffixes

| Suffix | Format | Examples |
|---|---|---|
| *(none)* | 3-decimal rate or logit; `Delta` and `Shift` always carry an explicit `+`/`-` sign | `0.214`, `+0.104`, `-3.032` |
| `Pct` | 1-decimal percentage with `\%` | `21.4\%`, `+10.4\%` |
| `PctVal` | 1-decimal percentage without `\%` (for table columns with `(%)` headers) | `21.4`, `+10.4` |

### Name Component Mapping

| Component | CSV Value | Macro Token |
|---|---|---|
| Detector head (`head`) | `orig_head`, `fourier`, `link_head`, `balanced_head` | `Orig`, `Fourier`, `Link`, `Balanced` |
| Factor (`factor`) | `jpeg`, `size` | `Jpeg`, `Size` |
| Real source (`real_source`) | `ffhq`, `imdb_wiki` | `Ffhq`, `Imdb` |
| Evaluation cell (`cell`) | `benchmark`, `reversed`, `same_R`, `same_F`, difference `reversed - benchmark` | `Bench`, `Rev`, `SameR`, `SameF`, `Delta` |
| Generator group (`fold_group`) | `1`, `2`, `3`, `4` (omitted = 4-group macro mean) | `GroupOne`, `GroupTwo`, `GroupThree`, `GroupFour` |
| Fold (`fold`) | `1`–`6` | `FoldOne`–`FoldSix` |

### Macro Families and Verified Examples (`paper/numbers/operating.tex`)

| Category | Naming Pattern | Concrete Macros and Verbatim Values |
|---|---|---|
| Summary row counts | `\opCountScoreRows`, `\opCountOperatingCells`, `\opCountThresholds`, `\opCountScoreShifts` | `\opCountScoreRows` → `1{,}241{,}568`; `\opCountOperatingCells` → `160`; `\opCountThresholds` → `24`; `\opCountScoreShifts` → `64` |
| Per-head / per-fold thresholds | `\op` + `Thresh<Head><Fold>`, `\op` + `Thresh<Head>Min`, `\op` + `Thresh<Head>Max`, `\opThreshTargetBpcerPct` | `\opThreshOrigMin` → `-5.369`; `\opThreshOrigMax` → `-3.005`; `\opThreshTargetBpcerPct` → `5.0\%`; `\opThreshValBpcerMaxPctTwoDec` → `5.02\%` |
| 4-group mean APCER / BPCER | `\op` + `<Head><Factor><Real><Apcer\|Bpcer><Cell>[Pct\|PctVal]` | `\opOrigJpegFfhqBpcerBenchPct` → `23.2\%`; `\opOrigJpegFfhqBpcerRevPct` → `58.7\%`; `\opOrigJpegFfhqBpcerDeltaPct` → `+35.5\%` |
| Per-group APCER / BPCER (groups 1–4) | `\op` + `<Head><Factor><Real><Group><Apcer\|Bpcer><Cell>[Pct\|PctVal]` | `\opOrigSizeFfhqGroupOneApcerRevPct` → `63.4\%` |
| Score shifts & decision flips (real side) | `\op` + `Shift<Head><Factor><Real>Real<Mean\|Median\|FracPos\|FlipRtoF\|FlipFtoR\|FlipTotal\|NFlipRtoF\|NTotal>` | `\opShiftOrigSizeImdbRealMean` → `+9.121`; `\opShiftOrigSizeImdbRealFlipRtoFPct` → `32.9\%`; `\opShiftOrigSizeImdbRealNFlipRtoF` → `5{,}437` |
| Score shifts & decision flips (fake side) | `\op` + `Shift<Head><Factor>Fake<Mean\|Median\|FracPos\|FlipRtoF\|FlipFtoR\|FlipTotal\|NFlipFtoR\|NTotal>` | `\opShiftBalancedSizeFakeMean` → `-0.697`; `\opShiftBalancedSizeFakeFlipFtoRPct` → `5.9\%` |
