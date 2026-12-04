# Face or file? A swap test of storage cues in frozen-backbone AI-generated face detection

**Preregistration protocol (anonymized for double-blind review).** This English version documents the study design frozen internally on 4 December 2026 at 16:26 (UTC+7). OSF records the submission date separately. This registration covers the planned swap test and training intervention. Section 9 discloses the completed metadata audit and prior use of the data. The implementation record is kept separately and will be frozen internally before official scoring.

---

## 1. Research questions

> When a face detector built on frozen DINOv3 recognizes images from a generator it has not seen, does it recognize generation traces on the face, or the way the file was stored?

| Question | Content | Type of analysis |
|---|---|---|
| Q1 | With generators held out of training, which associations between file characteristics and label carry over to the evaluation set? | Already completed (metadata audit, see section 9). No further confirmatory test |
| Q2 | On the same images from unseen generators, how much does the AUROC of a detector trained on original files change when we swap which class is JPEG-compressed or downscaled, and how much remains when both classes undergo the same processing? | **Swap test** (section 6) |
| Q3 | If only the size–label association is changed during training, does the detector become less sensitive to the swap while keeping its AUROC in same-size cells? | **Training intervention** (section 7) |

Only the decision rules in sections 6.3 and 7.2 are confirmatory. Every other analysis is descriptive: estimates with confidence intervals, no conclusions.

## 2. Data

**Source data.** The AI-Face benchmark (CC BY-NC-ND 4.0) contributes 14 analysis sources assigned to six fold groups. DALL-E 2, IF and Midjourney are pooled as `commercial_tools`. Real images come from IMDB-WIKI within AI-Face and from the original 1024×1024 PNG release of FFHQ.

**Main design.** A manifest of 47,356 images (sha256 of the manifest file: `4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d`). It contains a `person_cluster` column that reproduces the group assignment of all 23,678 real images: 8,095 person keys merged into 7,973 clusters, 107 clusters built from two or more keys. Real images come only from IMDB-WIKI; each group has as many real images as fake images.

| Group | Generators | Fake | Real |
|---|---|---|---|
| 1 | STGAN, STYLEGAN, commercial_tools | 3,809 | 3,809 |
| 2 | latent_diffusion, stylegan3, VQGAN | 6,000 | 6,000 |
| 3 | AttGAN, StableDiffusion1.5 | 4,000 | 4,000 |
| 4 | MMD_GAN, StableDiffusion_Inpainting | 2,869 | 2,869 |
| 5 | DCFace, MSG_STYLE_GAN | 3,000 | 3,000 |
| 6 | Palette, STARGAN | 4,000 | 4,000 |

**Six folds** (fold file sha256 `7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053`). In fold k, group k is test, group k+1 is validation (fold 6 uses group 1 as validation), the other four groups are training.

**Development fold:** fold 5 (test = group 5, validation = group 6).

**Fake sources of the clean swap test:** the four sources that are natively PNG 244 px.

| Group | Source | Images | Scored by the heads of fold |
|---|---|---|---|
| 1 | commercial_tools | 809 | 1 |
| 2 | stylegan3 | 2,000 | 2 |
| 3 | StableDiffusion1.5 | 2,000 | 3 |
| 4 | StableDiffusion_Inpainting | 1,869 | 4 |

**Real images of the swap test:**
- the preregistered FFHQ list (below), scored by the heads of all four folds 1–4;
- IMDB-WIKI real images of the test group of folds 1–4, for the size factor only, as a replication on the benchmark's own real source (these images carry a JPEG compression history).

**FFHQ.** Two disjoint lists drawn with fixed seeds from the 70,000 PNG 1024 images. **FFHQ is never used to train any detector.**

| List | Images | Seed | Use | sha256 of the list |
|---|---|---|---|---|
| Development | 300 | 2 | Pipeline checks before the second freeze | `6842bf306550731ae8eba01ae3ec2c9548b7e3279ce4447776725fb108ecce84` |
| Preregistered | 1,000 | 0 | Swap test (section 6). Scored only after the second freeze | `342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e` |

The preregistered list is drawn first from the 70,000 sorted file names; the development list from the remaining 69,000. A script checks that the lists are disjoint and contain no near-duplicate pair (pHash distance ≤ 2 bits) across them.

**Images reused from the earlier pilot:** every image whose id appears in the pilot manifest (sha256 `68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378`), 4,451 images.

**Resampling keys:**
- IMDB-WIKI real images: `person_cluster`;
- StableDiffusion1.5 and StableDiffusion_Inpainting: `identity` (key of the source Wikipedia image);
- commercial_tools, stylegan3 and FFHQ: the image.

## 3. Image processing

All operations act on files, before the model's own resize to 224. Resizing uses Pillow, bicubic, with antialiasing. "Saved as JPEG 95" means quality 95, 4:2:0 chroma subsampling, baseline. Pillow and libjpeg versions are recorded at run time.

**3.1. Versions for the JPEG factor** (all images 244 px):

| Source | PNG 244 | JPEG 244 |
|---|---|---|
| FFHQ | Resize 1024 → 244, save PNG | That PNG 244, saved as JPEG 95 |
| The four PNG 244 sources | Original file | Decode the original, save as JPEG 95 |

**3.2. Versions for the size factor** (every 112 version saved as PNG):

| Source | 244 version | 112 version |
|---|---|---|
| FFHQ | The PNG 244 of 3.1 | Resize **that same PNG 244** → 112, so real and fake images go through the same 244 → 112 step |
| IMDB-WIKI (test of folds 1–4) | Original file (JPEG 244) | Decode, resize 244 → 112 |
| The four PNG 244 sources | Original file | Resize 244 → 112 |

**3.3. Versions for intervention training** (every training image of every fold, real and fake):
- 244 version: if the side is not 244, resize to 244 and save PNG; if it is 244, use the original file;
- 112 version: resize to 112, save PNG.

## 4. Features

- **DINOv3 ViT-B/16** (`facebook/dinov3-vitb16-pretrain-lvd1689m`), frozen. Images resized directly to 224×224 (bicubic, no crop), colour-normalized with the model's configuration. The CLS vector at the output of the last layer.
- **Radial Fourier spectrum:** 192 values (3 channels × 64 radial bins).
- Stored as float16.

## 5. Detectors

**Common settings:** logistic regression, L2 penalty, C = 1 (fixed default, not tuned), lbfgs solver; features standardized by mean and standard deviation as listed; in the two intervention heads, the two versions of each original image have total weight 1. Each fold has its own set of heads. No configuration is selected on validation data.

| Head | Features | Training data, weight per image | Standardization | Role |
|---|---|---|---|---|
| Original head | DINOv3 CLS | Original files, weight 1 | Original-file statistics of the training set | Detector of Q2; reference of Q3 |
| Fourier spectrum | 192 values | Original files, weight 1 | Original-file statistics of the training set | Sensitivity control of Q2 |
| Association head | DINOv3 CLS | Both versions of 3.3. Real: 0.9 for 244, 0.1 for 112. Fake: 0.1 for 244, 0.9 for 112 | Statistics of both versions, equal weights | Q3 |
| Balanced head | DINOv3 CLS | Both versions of 3.3, 0.5 each | As above | Q3 |

**Threshold** (descriptive analyses only): in each fold and for each head, the 95th percentile of the "fake" score on real validation images, after the preprocessing the head was trained on (original files for the original head and the Fourier spectrum; the 244 version of 3.3 for the two intervention heads). A score above the threshold is "fake".

## 6. Q2: swap test

### 6.1. Cells

Each fake image is scored by the heads of the fold in which its group is test. Each FFHQ real image is scored by the heads of all four folds 1–4; each IMDB-WIKI real image by the heads of the fold in which its group is test. For each group k ∈ {1, 2, 3, 4}, AUROC is computed between the fake images of group k and the real images of the source under consideration, both scored by the heads of fold k.

**JPEG factor** (FFHQ real images):

| Cell | Real | Fake |
|---|---|---|
| Same, PNG | PNG 244 | PNG 244 |
| Same, JPEG | JPEG 244 | JPEG 244 |
| Benchmark direction | JPEG 244 | PNG 244 |
| Reversed direction | PNG 244 | JPEG 244 |

**Size factor** (FFHQ real images, and separately once with IMDB-WIKI real images):

| Cell | Real | Fake |
|---|---|---|
| Same, 244 | 244 | 244 |
| Same, 112 | 112 | 112 |
| Benchmark direction | 244 | 112 |
| Reversed direction | 112 | 244 |

### 6.2. Quantities

Let R be the level matching the benchmark's real images (JPEG for the JPEG factor, 244 for the size factor) and F the level matching its fake images (PNG, 112). A(x, y) is the AUROC with real images at level x and fake images at level y.

- **Primary quantity — swap gap:** for each head, factor, real source and group k: A(R, F) − A(F, R). The overall value is the mean over the four groups. This is the change in AUROC under processing, not "the part of performance that comes from a shortcut".
- **Real-side quantity:** A(R, y) − A(F, y), computed at y = F and y = R, then averaged. Only the real images change version; real images have no generation trace to lose.
- **Also reported:**
  - AUROC of the four cells per group;
  - fake-side quantity A(x, F) − A(x, R) at x = R and x = F (mixes the effect of storage with loss of generation traces; descriptive only);
  - score shift on real images: the "fake" logit of the level-F version minus the logit of the level-R version, per image; reported as mean, share of images with a positive shift, and number of images whose decision flips in each direction at the fixed threshold;
  - score shift on fake images (logit of the R version minus logit of the F version), descriptive only.

### 6.3. Decision rules

Applied to the original head, for each factor, on FFHQ (primary source). For the size factor, the same rules are run on IMDB-WIKI as a replication; the branch reached is reported but is not the main conclusion. In order:
1. **relies on this factor** if the mean swap gap ≥ 0.05, the lower bound of the 95% interval > 0, and at least 3 of 4 groups have a positive swap gap;
2. **relies on this factor in the reverse direction** if the mean ≤ −0.05, the upper bound of the 95% interval < 0, and at least 3 of 4 groups have a negative swap gap;
3. otherwise, **small net difference** if the 90% interval lies entirely within (−0.05, +0.05);
4. otherwise **inconclusive**.

**Statement about the real side:** the same rules 1–4 are applied to the real-side quantity. Only if it reaches branch 1 may we write that changing only the storage of the real images changed the AUROC. We do not attribute "most of the swap gap" to the file.

**Sensitivity control:** the same rules are applied to the Fourier spectrum. If, for a factor, the Fourier spectrum reaches neither branch 1 nor branch 2, a "small net difference" result of the original head for that factor is reported only as descriptive.

**Wording:**
- 0.05 AUROC is a practically meaningful difference chosen by the authors. Branch 1 rests on the point estimate: we write "estimate X, 95% interval [a; b]", not "certainly above 0.05";
- branch 1: "on four unseen PNG 244 generators, AUROC changes by X when [factor] is swapped between the classes". We do not write "the detector learned a shortcut from the training data";
- branch 3: "in this test, the net difference when swapping [factor] is below 0.05 AUROC". We do not write "the detector does not use shortcuts";
- if IMDB-WIKI reaches a different branch from FFHQ for the size factor, both are reported and the difference is tied to the JPEG history of IMDB-WIKI.

**Rationale for 0.05 AUROC** (measurement precision): the smallest fake source is commercial_tools with 809 images; the real set is 1,000 FFHQ images. By the Hanley–McNeil formula, the standard error of one AUROC is about 0.0078 at AUROC 0.90 and 0.0117 at AUROC 0.75; the corresponding 95% half-widths are about 0.015 and 0.023. The 0.05 threshold is about 2–3 times this sampling variation. The other sources have 1,869–2,000 images and vary less.

## 7. Q3: training intervention

### 7.1. Quantities

The association head and the balanced head are evaluated on the four size cells of 6.1, like the original head. FFHQ is the primary source; IMDB-WIKI is a replication.
- **Primary quantity — sensitivity reduction:** per group, |size swap gap of the association head| − |size swap gap of the balanced head|; mean over the four groups. The sign of the swap gap per group and per head is also reported.
- **Detection retention quantity:** mean AUROC of the two same-size cells (244 and 112) of the balanced head minus that of the association head, mean over the four groups.

### 7.2. Decision rules

On FFHQ (IMDB-WIKI runs the same rules, reported as replication):
1. **removing the association reduces sensitivity** if the sensitivity reduction ≥ 0.05, the lower bound of the 95% interval > 0, and at least 3 of 4 groups are positive;
2. **dependence removed** if 1 holds and the size swap gap of the balanced head reaches "small net difference" under 6.3;
3. **detection retained** if the lower bound of the two-sided 90% interval (i.e. the one-sided 95% interval) of the detection retention quantity > −0.02. If not, only the observed AUROC drop with its interval is reported.

**Also reported:** original head versus association head, real-side and fake-side quantities for the three heads, score shift on real images for the three heads, per-group results.

**Wording:** the intervention only removes the association at the output size; each source's earlier resizing and compression history remains. The association head uses the predefined 0.9/0.1 weighting and does not reproduce the benchmark's exact share of small fake images (28–51% depending on the fold).

## 8. Statistics

- **Groups 1–4 are the units averaged over**, not four independent samples. Main results always include the four values, their mean and the number of groups sharing a sign. "At least 3 of 4 groups with the same sign" is only a sign-consistency criterion over four fixed groups: the heads share training data and the four groups share the FFHQ images.
- **No sign test or p-value is used to draw conclusions.** The folds share training groups, so the groups are not independent.
- **Confidence intervals:** bootstrap with 2,000 replicates, seed 2026, 95% and 90% percentile intervals.
  - Resampling is done separately within each class, by the keys of section 2.
  - One set of indices is shared by all cells, factors and heads. The four-group mean is computed within each replicate.
  - FFHQ images are resampled once per replicate and shared by all four groups.
  - The interval describes uncertainty from the image sample given the fitted heads; it does not include variation from the choice of generators or groups.
- **Sensitivity row:** every main result is recomputed after removing StableDiffusion_Inpainting (i.e. group 4; three groups remain and the sign requirement becomes 3/3) and every remaining image that appears in the earlier pilot (by image id). Heads are not refitted; filtering is done at scoring time, then the mean and bootstrap are recomputed on exactly those three groups. This row changes the source set and the image set at once, so if a conclusion changes we can only say the result is sensitive to this combined filter.
- **Scope of conclusions:** four PNG 244 generators under this split, DINOv3 ViT-B/16 last layer, the two factors at the chosen levels.
- Figures are reported to 3 decimals.

## 9. Prior knowledge of the data and data-use rules

**What has already been done or seen** (disclosed in full):
- **Metadata audit (Q1) is complete.** All files of the 16 AI sources and IMDB-WIKI were read: each source has exactly one format and one size. Metadata-only classifiers (file extension, file size, decision trees on size and on all metadata) were evaluated on every held-out generator of the six folds; a depth-3 tree on all metadata reaches AUROC 1.0 on 13 of 14 held-out generators. These results motivated the present design.
- **Earlier pilot.** An earlier pilot (32,000 images, a different split) trained and evaluated detectors on AI-Face. The authors saw its validation and test results, including those of STARGAN and StableDiffusion_Inpainting as test generators. **4,451 images** of the main design appear in that pilot (real: 805 train, 393 val, 391 test; fake: 660 train, 1,306 val, 896 test). The present design was built after seeing the audit and pilot results. No set in this study is called a "fully independent test".
- **At the first internal freeze, no detector of the present study had been scored** on any test image, on validation images of folds 1–4 and 6, or on the preregistered FFHQ list.

**Rules:**
- Any manual work only looks at the validation set of fold 5 (group 6) and the development FFHQ list. Dry runs of the swap test on this fold use STARGAN (PNG 256) as the trial fake source.
- Nobody looks at detector scores on validation or test data of folds 1–4 and 6 before the second freeze.
- Extracting features for any image before the freeze is allowed, because feature extraction produces no score.
- Scoring test data, validation data of folds 1–4 and 6, and the preregistered FFHQ list happens only after the second freeze, once per head and per cell, with the frozen scripts.
- Descriptive analyses run only after the second freeze, from the same score output.

## 10. Descriptive analyses (planned, no conclusions)

1. AUROC of the original head on each of the 14 generators when it is test (original files), next to the AUROC of the metadata tree.
2. The same-size 112 cell for all 14 generators: AUROC of the original head and the balanced head when every test image (real and fake) goes through the 112 version.
3. APCER and BPCER at the fixed threshold (BPCER 5% on validation) for each cell of the swap test.
4. Residual file-level shortcuts: the audit's metadata classifiers rerun on the files of each cell, read as |AUROC − 0.5|.

If time runs short, analyses 2 and 4 are dropped first, then the IMDB-WIKI replication of Q3. Q2 is kept for both factors.

## 11. Freezes and deviations

| Internal freeze | Time (UTC+7) | Content |
|---|---|---|
| Study design | 4 Dec 2026, 16:26 | Research questions, data, image processing, features, detectors, outcome quantities, decision rules and statistics (sections 1–8), and the data-use rules in section 9 |
| Implementation | Planned for before the first official scoring | Code commits and script paths, library versions (Pillow, libjpeg, torch, transformers), sha256 of the DINOv3 weights, technical checks on the development fold, and measured run time |

After a freeze, frozen content is not edited. Any change is logged with its reason and time; the affected part becomes exploratory.

## 12. Data protection

Face images are personal data. Face images, manifests containing identity keys and per-image scores stay on the authors' infrastructure and are not attached to this registration.
