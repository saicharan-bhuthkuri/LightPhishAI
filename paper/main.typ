#import "@preview/charged-ieee:0.1.4": ieee

#set page(numbering: "1", number-align: center)

#show: ieee.with(
  title: [LightPhishAI: Diagnosing Modality Collapse and Hardening a Lightweight Offline Multimodal Edge Phishing Detector],
  abstract: [
    Modern phishing campaigns fuse obfuscated uniform resource locators (URLs), visually cloned login interfaces, and ephemeral domain infrastructure to evade unimodal defenses. Yet high-accuracy multimodal pipelines built on large transformers or multi-stage brand detectors remain ill-suited to offline, CPU-only Internet of Things (IoT) and edge gateways. This paper presents *LightPhishAI* (`v0.3.0`), an offline-runnable multimodal phishing-detection architecture designed around modular, swappable encoders and auditable adaptive attention fusion. Grounded in recent multimodal optimization and shortcut-learning literature, we redesign the initial reference architecture (`v0.2.0`) by replacing standard convolutions and batch normalization with depthwise-separable convolutions, Group Normalization (`GroupNorm`), and Squeeze-and-Excitation (SE) channel attention; adding a masked 1D convolutional n-gram stem with mean–max pooling to the bidirectional GRU URL encoder; introducing residual `LayerNorm` metadata encoding; and fortifying fusion with `LayerNorm` projection balancing, temperature scaling, training-time modality dropout, and attention-entropy regularization. Across the full network (`|V| = 40`, `d_m = 3`), parameter count drops 32.7% from 365,764 to 246,308 (with the image encoder shrinking 73.6%, from 258,048 to 68,128 parameters), serialized checkpoint size drops to 0.971 MB (0.940 MB fp32 weights), and uncontested single-sample CPU latency averages 11.362 ms (9.804 ms p50, 16.692 ms p95 over 50 runs). In controlled 3-seed ablations on the bundled 60-sample synthetic dataset, our diagnostics expose two failure modes—*modality collapse* ($H(overline(w)) < 0.001$ nats in `v0.2.0`) and *tiny-batch `BatchNorm2d` failure* (`img_only` accuracy 0.528, loss 1.1463)—and show that `GroupNorm` plus regularized fusion achieves 1.000 ± 0.000 accuracy, 0.0464 ± 0.0216 validation BCE loss, and balanced attention entropy ($H(overline(w)) = 1.038 plus.minus 0.038$ nats; $1.092 plus.minus 0.005$ with entropy regularization alone). We emphasize that the bundled synthetic dataset cannot validate real-world detection efficacy and outline concrete steps for domain-grouped benchmarking.
  ],
  authors: (
    (
      name: "Author Name",
      department: [Department / Laboratory],
      organization: [Institution Name],
      location: [City, Country],
      email: "author@example.edu",
    ),
  ),
  index-terms: (
    "Phishing detection",
    "Multimodal learning",
    "Modality collapse",
    "Edge and IoT security",
    "Group Normalization",
    "Explainable AI",
  ),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction

Phishing attacks exploit the intersection of deceptive language, visual impersonation, and rapidly rotated web infrastructure to harvest user credentials and deliver malicious payloads @do2022deep. Contemporary campaigns evade unimodal filters by pairing benign-looking redirected URLs with cloned login pages, or by hosting spoofed templates on newly registered domains lacking valid TLS histories @lin2021phishpedia @liu2022inferring. Multimodal learning offers a principled defense by jointly modeling lexical, visual, and structural evidence @baltrusaitis2019multimodal.

In edge and IoT deployments—such as campus gateways, embedded browser guards, or air-gapped enterprise proxies—accuracy cannot be pursued in isolation. Multi-stage object detectors, logo-matching databases, and large pretrained transformers impose memory, latency, and download dependencies incompatible with lightweight CPU-only nodes @he2024tinybert. Equally important, security-critical ML pipelines frequently suffer silent methodological failures: train/test leakage, spurious shortcuts, preprocessing drift, and uninformative post-hoc explanations @arp2022dos @geirhos2020shortcut.

This paper investigates these architectural and methodological tensions through *LightPhishAI* (`v0.3.0`), an open-source, offline-runnable multimodal reference system that operates directly on raw URL strings, rendered $224 times 224$ RGB screenshots, and tabular domain/TLS/WHOIS metadata. Rather than treating the initial reference prototype (`v0.2.0`) as final, we conduct an empirical audit informed by multimodal-optimization theory @wang2020what @wu2022greedy and engineer a measurably smaller, better-calibrated architecture (`v0.3.0`).

Our contributions are fourfold:
+ *Literature-grounded `v0.3.0` architecture:* We replace heavy standard convolutions and batch normalization with depthwise-separable blocks @sandler2018mobilenetv2, `GroupNorm` @wu2018group, and SE attention @hu2018squeeze, add a masked Conv1d n-gram stem and mean–max pooling to the BiGRU URL encoder @le2018urlnet @cho2014learning, and introduce `LayerNorm`-balanced, temperature-scaled fusion with modality dropout and entropy regularization—reducing total parameters by 32.7% (`365,764` $arrow.r$ `246,308`) and checkpoint size below 1 MB (`0.971 MB`).
+ *Diagnosis of two real failure modes:* Using Shannon attention entropy and per-seed ablations, we quantitatively uncover (i) *modality collapse* onto byte-identical synthetic screenshots in `v0.2.0` ($w_("img") = 0.9999$, $H < 0.001$ nats) and (ii) *tiny-batch `BatchNorm2d` running-stat breakdown* in the initial `v0.3.0` draft (`img_only` accuracy 0.528, loss 1.1463), remedied via `GroupNorm` (improving `img_only` loss 20.4$times$ to 0.0562 and accuracy to 1.000).
+ *Hardened, reproducible ML engineering:* We document leak-free stratified splitting, persisted `MinMaxScaler` with inference clipping, masked padding, `weights_only=True` loading, companion ONNX `.meta.json` state, conditioned SHAP/LIME attribution, batch inference, Windows lifecycle automation, and zero-error static typing.
+ *Controlled ablation and mitigation study:* We report 3-seed mean $plus.minus$ SD ablations across unimodal and regularized multimodal variants, explicitly separating pipeline verification from real-world phishing benchmarks @arp2022dos @lepochat2019tranco.

The remainder of this paper is organized as follows. Section II reviews phishing-detection, multimodal-optimization, and edge-efficiency literature. Section III contrasts related work and defines four research gaps. Section IV details the `v0.2.0` $arrow.r$ `v0.3.0` architecture and hardened pipeline. Section V formalizes evaluation metrics. Section VI presents the dataset audit and experimental protocol. Section VII reports comparative, ablation, latency, and verification results. Section VIII interprets failure modes and threats to validity. Section IX concludes with future directions.

= Literature Review

== Surveys, Lexical URLs, and Lightweight IoT Transformers
Systematic reviews of deep learning for phishing detection highlight rapid progress alongside persistent gaps in dataset realism, interpretability, training cost, and deployment efficiency @do2022deep. Character- and word-level neural encoders such as URLNet @le2018urlnet demonstrated that raw URL strings capture discriminative lexical motifs (brand keywords, suspicious TLDs, encoded redirects) without brittle hand-engineered rules. For sequential modeling without external pretrained weights, GRUs @cho2014learning offer strong context propagation at lower cost than LSTMs. More recently, He et al. @he2024tinybert combined TinyBERT @jiao2020tinybert with stacked gradient-boosted ensembles specifically for IoT/edge phishing URL detection, underscoring growing demand for compact, low-latency detectors—though still restricted to lexical/URL input alone.

== Visual Webpage Phishing Detection
Visual approaches target zero-day clones whose URLs evade lexical filters. VisualPhishNet @abdelnabi2020visualphishnet learned triplet-CNN visual profiles to measure page similarity against trusted sites. Phishpedia @lin2021phishpedia improved precision by pairing logo detection with Siamese brand recognition, and PhishIntention @liu2022inferring added dynamic interaction analysis to confirm credential-harvesting intent. Despite strong empirical performance on brand-impersonation benchmarks, multi-stage detectors depend on curated brand-logo databases and heavy vision backbones, motivating compact single-pass encoders inspired by MobileNetV2 @sandler2018mobilenetv2 and Squeeze-and-Excitation channel recalibration @hu2018squeeze.

== Multimodal Fusion, Greedy Learning, and Shortcut Behavior
Taxonomy work by Baltrušaitis et al. @baltrusaitis2019multimodal categorizes multimodal architectures by representation, fusion, and alignment. However, jointly training heterogeneous branches introduces severe optimization asymmetries: Wang et al. @wang2020what showed that unimodal encoders converge and overfit at different rates, often degrading joint models relative to strong unimodal baselines. Wu et al. @wu2022greedy further characterized the *greedy learner* phenomenon, where networks latch onto whichever modality reduces training loss fastest and starve slower branches of useful gradients. In security datasets with synthetic or template artifacts, this amplifies *shortcut learning* @geirhos2020shortcut, yielding near-perfect validation metrics that fail under real-world shift @arp2022dos.

== Normalization, Explainability, and Security-ML Rigor
Although batch normalization @ioffe2015batch accelerates convergence on large, diverse mini-batches, its dependence on mini-batch statistics causes degradation when batches are small, low-variance, or mismatched between training and single-sample inference (`B = 1`). Group Normalization @wu2018group normalizes across channel groups per sample, restoring batch-size invariance essential for edge deployment. Meanwhile, LIME @ribeiro2016trust and SHAP @lundberg2017unified enable post-hoc local attribution—provided they operate on faithful inputs and identical training scalers. Finally, Arp et al. @arp2022dos catalog ten common pitfalls in security ML (including data leakage, spurious correlations, and improper splits), while Tranco @lepochat2019tranco addresses manipulation risks in benign top-site evaluation corpora.

= Related Work and Research Gap

@tab:compare positions LightPhishAI qualitatively against representative lexical, visual, backbone, and multimodal-theory works using verifiable architectural properties.

#figure(
  scope: "parent",
  placement: top,
  caption: [Qualitative Comparison of Related Phishing-Detection Systems and Compact Backbones],
  [
    #table(
      columns: (1.42fr, 1.32fr, 0.78fr, 0.92fr, 1.05fr),
      inset: 3.5pt,
      align: (left, left, center, center, left),
      table.header([*System / Backbone*], [*Modalities*], [*Offline-First*], [*Built-in XAI*], [*Primary Role*]),
      [URLNet @le2018urlnet], [URL (char + word)], [Yes], [No], [Lexical URL CNN],
      [He et al. @he2024tinybert], [URL text (IoT/edge)], [Pretrained#super[a]], [No], [TinyBERT + stacking],
      [VisualPhishNet @abdelnabi2020visualphishnet], [Screenshot similarity], [Partial#super[b]], [Nearest ref.], [Triplet CNN visual],
      [Phishpedia @lin2021phishpedia], [Screenshot + logo ref.], [Partial#super[b]], [Brand match], [Hybrid logo detector],
      [PhishIntention @liu2022inferring], [Screenshot + dynamics], [Partial#super[b]], [Intent trace], [Dynamic vision system],
      [TinyBERT @jiao2020tinybert], [Text only], [Pretrained#super[a]], [No], [Distilled NLP encoder],
      [MobileNetV2 @sandler2018mobilenetv2], [Image only], [Pretrained#super[a]], [No], [Compact vision encoder],
      [*LightPhishAI (`v0.3.0`)*], [*URL + Image + Meta*], [*Yes*], [*Attn.+SHAP/LIME*], [*Auditable edge ref.*],
    )
    #v(2pt)
    #align(left)[#text(size: 7.2pt)[#super[a]Uses downloaded pretrained weights prior to offline fine-tuning. #super[b]Requires reference trusted-site/brand-logo databases and pretrained detectors.]]
  ],
) <tab:compare>

From the reviewed literature, four intertwined gaps motivate this work:
+ *G1 — Unimodal vs. heavyweight multimodal trade-off:* Lightweight IoT detectors @he2024tinybert @le2018urlnet inspect URLs only, while visually grounded detectors @abdelnabi2020visualphishnet @lin2021phishpedia @liu2022inferring incur heavy compute and logo-database dependencies without integrating structured domain metadata.
+ *G2 — Tiny-batch normalization instability in edge prototypes:* Prototype CNNs routinely adopt `BatchNorm2d` @ioffe2015batch without validating behavior under small batches or low-variance inputs, risking silent train–`eval` divergence on CPU-only edge deployment @wu2018group.
+ *G3 — Unmonitored greedy fusion and shortcut learning:* Standard fusion heads rarely report attention entropy or ablations, obscuring modality collapse @wang2020what @wu2022greedy @geirhos2020shortcut and creating false confidence on small or biased datasets @arp2022dos.
+ *G4 — Reproducibility and explanation mismatch:* Missing scaler persistence, unversioned ONNX graphs, and zero-tensor SHAP/LIME wrappers disconnect reported diagnostics from real inference @ribeiro2016trust @lundberg2017unified.

= Methodology <sec:method>

LightPhishAI `v0.3.0` (internal architecture version `v2`) maps a triple $(x^("url"), x^("img"), x^("meta"))$ to a phishing logit $z in RR$ and a normalized three-element attention vector $w in Delta^2$. @fig:arch illustrates the upgraded pipeline, and @tab:archdiff contrasts module-level changes from `v0.2.0` to `v0.3.0`.

#figure(
  scope: "parent",
  placement: top,
  image("figures/architecture.svg", width: 86%),
  caption: [LightPhishAI `v0.3.0` architecture (`v2`, 246,308 total parameters at $|V| = 40$, $d_m = 3$): masked Conv1d–BiGRU URL encoder, depthwise-separable `GroupNorm`+SE image encoder, residual `LayerNorm` metadata MLP, and balanced temperature-scaled attention fusion.],
) <fig:arch>

#figure(
  caption: [Architectural Upgrade: `v0.2.0` (`v1`) vs. `v0.3.0` (`v2`, $|V|=40, d_m=3$)],
  table(
    columns: (1.28fr, 0.72fr, 0.72fr, 0.65fr),
    inset: 3.5pt,
    align: (left, right, right, right),
    table.header([*Module*], [*`v0.2.0`*], [*`v0.3.0`*], [*Delta*]),
    [`TextEncoderTiny`], [52,480], [97,984], [+86.7%],
    [`ImageEncoderLite`], [258,048], [68,128], [*--73.6%*],
    [`MetadataEncoderMLP`], [4,416], [4,672], [+5.8%],
    [`AttentionFusion`], [42,499], [66,947], [+57.5%],
    [`ClassifierHead`], [8,321], [8,577], [+3.1%],
    table.hline(),
    [*Total Parameters*], [*365,764*], [*246,308*], [*--32.7%*],
    [*Checkpoint Size*], [*1.417 MB*], [*0.971 MB*], [*--31.5%*],
  ),
) <tab:archdiff>

== Multi-Scale Masked URL Encoder (`TextEncoderTiny v2`)
`CharTokenizer` lowercases URLs, maps characters against a 49-symbol allowlist (unknowns to `_`, `<pad>` $= 0$, `<unk>` $= 1$), and pads/truncates to $L = 96$. Embedded tokens ($E = 64$, `padding_idx=0`) pass through a masked residual 1D convolution (`kernel=3, padding=1`, GELU) to extract local character n-grams @le2018urlnet before entering a bidirectional GRU ($H = 64$/direction) @cho2014learning producing $h_l in RR^(128)$. With mask $m_l = bb(1)[x^("url")_l != 0]$ and indicator $a = bb(1)[sum_l m_l > 0]$, we combine masked mean and masked max pooling:
$
  mu = (sum_(l=1)^L m_l h_l) / (max(1, sum_(l=1)^L m_l)), quad
  nu = max_(l: m_l = 1) h_l dot a, \
  t = a dot "LN"("Linear"([mu; nu])) in RR^(128)
$ <eq:textpool>
so global URL structure and sharp local tokens (e.g., `login`, `@`, `.co`) are both preserved while all-pad inputs map deterministically to zero.

== Depthwise-Separable `GroupNorm`+SE CNN (`ImageEncoderLite v2`)
Screenshots resized to $224 times 224$ RGB ($[0, 1]$) traverse a stride-2 stem ($3 arrow.r 24$) and five MobileNetV2-inspired depthwise-separable blocks (`DSConvBlock`: depthwise $3 times 3$ + pointwise $1 times 1$, `ReLU6`, residual skip when stride $=1$ and channels match) @sandler2018mobilenetv2 scaling channels $24 arrow.r 32 arrow.r 64 arrow.r 96 arrow.r 128 arrow.r 128$. Every normalization layer uses *`GroupNorm(8, C)`* @wu2018group instead of `BatchNorm2d`, eliminating mini-batch running-statistic drift across small training batches and `B=1` edge inference. A final Squeeze-and-Excitation block @hu2018squeeze (`reduction=4`) recalibrates channel responses prior to global average pooling, linear projection, and `LayerNorm` ($i in RR^(128)$). Parameter count drops 73.6% (`258,048` $arrow.r$ `68,128`).

== Residual Metadata Encoder and Bounded Scaling
`domain_age`, `ssl_valid`, and `whois_count` are scaled via `MinMaxScaler`:
$
  tilde(x)_j = (x_j - min_j) / (max_j - min_j)
$ <eq:minmax>
with `max_j = min_j + 1` for constant columns and optional inference clipping (`[-1.0, 2.0]`) to bound extreme out-of-distribution inputs. `MetadataEncoderMLP v2` applies `Linear(3, 64)`–`LN`–`GELU`, followed by a residual block (`Dropout(0.1)`–`Linear(64,64)`–`LN`–`GELU`), yielding $m in RR^(64)$.

== Balanced Temperature-Scaled Fusion & Regularized Objective
Projected modality embeddings are `LayerNorm`-normalized ($t', i', m' in RR^(128)$) so no single branch dominates by raw magnitude @wang2020what. During training, optional *modality dropout* ($p_d = 0.2$) independently zeroes each modality while guaranteeing at least one remains active @wu2022greedy. A two-layer scorer (`384 -> 64 -> 3`, GELU) divided by temperature $tau = 1.5$ computes:
$
  w &= "softmax"(s([t'; i'; m']) / tau), \
  f &= w_1 t' + w_2 i' + w_3 m'
$ <eq:fusion>
Training minimizes entropy-regularized binary cross-entropy with optional label smoothing $epsilon$:
$
  cal(L) = cal(L)_("BCE")(z, tilde(y)) - lambda H(w), quad
  H(w) = -sum_(k=1)^3 w_k ln w_k
$ <eq:loss>
where $tilde(y) = y(1 - epsilon) + 0.5 epsilon$ (default $epsilon = 0$, $lambda = 0.05$), optimized with `AdamW` (the decoupled weight-decay variant of Adam @kingma2015adam; `lr=1e-3`, `weight_decay=1e-4`), cosine annealing (`CosineAnnealingLR`), and gradient clipping (`max_norm=1.0`).

#block(
  width: 100%,
  breakable: false,
  inset: 6pt,
  radius: 2pt,
  fill: luma(246),
  stroke: 0.6pt + luma(160),
)[
  *Algorithm 1: Leak-Free Hardened Training (`train.py`)*\
  1: Seed `random`, `numpy`, and `torch`.\
  2: Validate CSV schema (`url`, `image_path`, `label`, metadata cols).\
  3: Stratified split `df` $arrow.r$ (`train_df`, `val_df`) *before* fitting.\
  4: Fit `CharTokenizer` and `MinMaxScaler` strictly on `train_df`.\
  5: Train `LightPhishAI` (`v2`) via Eq. @eq:loss with `AdamW`, cosine LR, grad clip `1.0`, and modality dropout $p_d$.\
  6: Evaluate `val_loss`, `Acc`, `P`, `R`, `F1`, `ROC-AUC`, and `val_H` each epoch; keep lowest-`val_loss` checkpoint; stop on `patience`.\
  7: Save `{arch_version, model_config, model_state, vocab, max_len, meta_in_dim, meta_cols, scaler}`.
]

= Evaluation Metrics

We report three complementary metric families covering predictive quality, fusion balance, and edge suitability:

== Classification Metrics
At decision threshold $0.5$ with zero-division guards:
$
  "Acc" &= ("TP" + "TN") / ("TP" + "TN" + "FP" + "FN"), \
  "Precision" &= "TP" / ("TP" + "FP"), quad "Recall" = "TP" / ("TP" + "FN"), \
  "F1" &= (2 dot "Precision" dot "Recall") / ("Precision" + "Recall")
$ <eq:metrics>
supplemented by threshold-independent `ROC-AUC` (when both classes are present) and validation BCE loss for calibration and best-checkpoint selection.

== Fusion-Health Metric (Attention Entropy)
To detect greedy collapse directly, we compute the Shannon entropy $H(overline(w)) = -sum_(k=1)^3 overline(w)_k ln overline(w)_k$ of the mean validation attention vector $overline(w)$, bounded in $[0, ln 3]$ nats ($ln 3 approx 1.0986$). Values approaching $ln 3$ indicate balanced participation; values approaching $0$ diagnose single-modality collapse.

== Edge-Efficiency Metrics
We measure (i) total and per-module parameter counts, (ii) raw fp32 parameter memory and serialized `.pt` size (MB), and (iii) single-sample CPU latency (`mean`, `p50`, and `p95` in ms) via `time.perf_counter()` over 50 timed runs following 10 warmup passes at `B=1`.

= Experimental Setup

== Synthetic Dataset Audit (`data/toy_data.csv`)
The bundled dataset contains 60 rows (25 legitimate, 35 phishing; URL lengths 30–42 chars, mean $36.68 plus.minus 4.39$). @tab:data reveals severe separability and image-duplication artifacts: `domain_age` has zero class overlap (400.55–3947.67, mean 2402.30 vs. 4.43–298.70, mean 149.83 days), `ssl_valid` is identically 0.0 for all phishing samples, *all 25 legitimate screenshots are byte-identical* (`md5: b282946b`, 750 B), and *all 35 phishing screenshots are byte-identical* (`md5: 27f8bc0d`, 727 B). Following Arp et al. @arp2022dos, we treat this corpus strictly as a controlled diagnostic/smoke-test probe rather than a real-world benchmark.

#figure(
  caption: [Audit of Bundled Synthetic Dataset (`data/toy_data.csv`, $N = 60$)],
  table(
    columns: (0.68fr, 0.35fr, 1.32fr, 0.90fr, 1.15fr),
    inset: 3.5pt,
    align: (left, right, center, center, left),
    table.header([*Class*], [*$N$*], [*`domain_age`*], [*`ssl_valid`*], [*Image MD5*]),
    [Legit (`0`)], [25], [400.55--3947.67], [0.0 / 0.92 / 1.0], [`b282946b` (750 B)],
    [Phish (`1`)], [35], [4.43--298.70], [0.0 / 0.00 / 0.0], [`27f8bc0d` (727 B)],
  ),
) <tab:data>

== Protocol and Environment
Experiments ran offline on Windows CPU using Python 3.14.3, PyTorch 2.9.1+cpu @paszke2019pytorch, NumPy 2.4.3, pandas 3.0.1, Pillow 12.1.1, and scikit-learn 1.8.0. All ablations used 3 seeds (`0, 1, 2`), 80/20 stratified splits (48 train / 12 val), 8 epochs, `batch_size=16`, `lr=1e-3`, `weight_decay=1e-4`, and `max_len=96`, executed via `paper/run_experiments.py` and logged to `paper/experiment_results.json`.

= Results

== Diagnosis 1: `v0.2.0` Modality Collapse vs. `v0.3.0` Balance
In `v0.2.0` (`seed=42`, 10 epochs, unnormalized fusion), validation loss converged to 0.0000 (`val_acc=1.000`), but mean validation attention collapsed monotonically onto the image stream: $w_("img")$ climbed from `0.3243` (Epoch 1, $H = 1.0984$ nats) to `0.9406` (Epoch 5, $H = 0.2651$) and `0.9999` (Epoch 10, $H < 0.001$ nats), starving both text and metadata branches.

== Diagnosis 2: `BatchNorm2d` vs. `GroupNorm` (3-Seed Evidence)
When first upgrading `ImageEncoderLite` to a 6-stage depthwise-separable CNN using `BatchNorm2d` @ioffe2015batch (11 BN layers, only 3 batches/epoch), `img_only` failed catastrophically in `eval()` mode (`loss = 1.1463 ± 0.2808`, `acc = 0.528`, `F1 = 0.491`), dragging every multimodal variant down to `acc = 0.861` (predicting the majority class on seed 0; `v2_default` `loss = 0.3967 ± 0.4810`). Replacing `BatchNorm2d` with *`GroupNorm(8, C)`* @wu2018group eliminated running-stat drift immediately: `img_only` improved *20.4$times$* in loss (`1.1463` $arrow.r$ *`0.0562 ± 0.0331`*) and reached *`1.000`* accuracy across all three seeds, while `v2_default` improved from `0.861` to *`1.000`* accuracy and *`0.0464 ± 0.0216`* loss.

== 3-Seed Ablation and Mitigation Study (`v0.3.0` + `GroupNorm`)
@tab:ablation, @fig:multi, and @fig:ablation report final Epoch-8 results across all seven controlled configurations.

#figure(
  scope: "parent",
  placement: top,
  caption: [3-Seed Epoch-8 Ablation and Mitigation Study (`v0.3.0` with `GroupNorm`, Seeds `0, 1, 2`; $H_("max") = ln 3 approx 1.0986$ nats)],
  table(
    columns: (1.28fr, 0.92fr, 0.52fr, 0.52fr, 1.25fr, 0.88fr),
    inset: 3.5pt,
    align: (left, right, right, right, center, right),
    table.header([*Configuration*], [*Val Loss*], [*Acc*], [*F1*], [*Mean $[w_t, w_i, w_m]$*], [*$H(overline(w))$*]),
    [`url_only`], [0.0626 $plus.minus$ 0.0407], [1.000], [1.000], [`[.889, .055, .056]`], [0.397 $plus.minus$ 0.220],
    [`img_only` (BN, pre-fix)], [1.1463 $plus.minus$ 0.2808], [0.528], [0.491], [`[.135, .747, .118]`], [0.706 $plus.minus$ 0.273],
    [`img_only` (GN)], [0.0562 $plus.minus$ 0.0331], [1.000], [1.000], [`[.132, .764, .103]`], [0.687 $plus.minus$ 0.189],
    [`meta_only`], [0.1062 $plus.minus$ 0.0923], [0.972], [0.978], [`[.177, .205, .619]`], [0.911 $plus.minus$ 0.111],
    [`v2_unreg` ($tau=1.0$)], [*0.0340 $plus.minus$ 0.0115*], [1.000], [1.000], [`[.354, .265, .381]`], [1.033 $plus.minus$ 0.086],
    [`v2_moddrop` ($p_d=0.3$)], [0.0776 $plus.minus$ 0.0448], [1.000], [1.000], [`[.390, .305, .305]`], [0.995 $plus.minus$ 0.014],
    [`v2_entreg` ($lambda=0.1$)], [0.0356 $plus.minus$ 0.0150], [1.000], [1.000], [`[.286, .363, .350]`], [*1.092 $plus.minus$ 0.005*],
    [*`v2_default`* ($p_d=.2, lambda=.05$)], [0.0464 $plus.minus$ 0.0216], [*1.000*], [*1.000*], [*`[.323, .368, .309]`*], [1.038 $plus.minus$ 0.038],
  ),
) <tab:ablation>

#figure(
  scope: "parent",
  placement: top,
  image("figures/multiseed_mitigation.svg", width: 96%),
  caption: [3-seed training trajectories (`GroupNorm`, shaded $plus.minus$1 SD): (a) validation BCE loss, (b) balanced modality weights in `v0.3.0` default (`p_d=0.2`, `lambda=0.05`, `tau=1.5`), and (c) attention entropy $H(overline(w))$ remaining near $ln 3 approx 1.0986$ nats.],
) <fig:multi>

#figure(
  image("figures/ablation_summary.svg", width: 100%),
  caption: [Epoch-8 ablation comparison across unimodal and regularized multimodal variants (3-seed mean $plus.minus$ SD): (a) validation BCE loss and (b) attention entropy $H(overline(w))$.],
) <fig:ablation>

Three findings stand out: (i) multimodal fusion (`v2_unreg`: `0.0340`, `v2_entreg`: `0.0356`) outperforms *every* unimodal baseline in validation loss (`url_only`: `0.0626`, `img_only`: `0.0562`, `meta_only`: `0.1062`); (ii) `LayerNorm` projection balancing alone raises entropy dramatically over `v0.2.0` (`0.000` $arrow.r$ `1.033`); and (iii) entropy regularization (`v2_entreg`) achieves the tightest balance across seeds ($H = 1.092 plus.minus 0.005$ nats) with negligible loss overhead (`+0.0016`).

== Footprint, Latency, and Verification (`v0.3.0`)
Measured uncontested on CPU (10 warmup, 50 timed runs) against the regenerated demo checkpoint (`artifacts/models/lightphishai_demo.pt`, `seed=42`, 2 epochs: `val_loss=0.2981`, `val_acc=1.000`, `val_H=1.085`, down from `v0.2.0`'s `val_loss=0.6377` and pre-`GroupNorm` `0.4698`):
- *Parameters & size:* `246,308` params (down 32.7%), `0.940 MB` fp32 weights, `0.971 MB` serialized checkpoint (sub-megabyte).
- *CPU latency:* `11.362 ms` mean, `9.804 ms` p50, `16.692 ms` p95 (vs. `v0.2.0`'s `12.357 ms` mean / `15.821 ms` p95).
- *Code quality & tests:* `7/7` `unittest` cases in `tests/test_smoke.py` pass in `3.164 s` with zero warnings (including `predict_batch()` parity, compact budget `< 260k` params, and modality dropout determinism in `eval()`). Pyrefly reports `0 errors` and `0 warnings` across `src/`, `scripts/`, and `tests/`.

= Discussion

== Interpreting Optimization Asymmetry and Normalization
Our results empirically confirm two principles from multimodal and edge-vision literature. First, modality-balancing normalization (`LayerNorm` on projected embeddings) plus entropy regularization ($-lambda H(w)$) directly counteracts the greedy-learner tendency identified by Wang et al. @wang2020what and Wu et al. @wu2022greedy, keeping URL, visual, and metadata pathways active even when one modality is trivially separable. Second, replacing `BatchNorm2d` with `GroupNorm` @wu2018group proved far more impactful for small-batch stability than architectural capacity alone—turning a failing image branch into a reliable encoder invariant to `B=1` edge inference.

== Threats to Validity and Current Limitations
+ *Synthetic dataset:* All reported accuracy/loss metrics come from the 60-row synthetic `toy_data.csv` and *cannot* establish real-world phishing detection accuracy @arp2022dos @geirhos2020shortcut. Validation on large, diverse, domain-grouped corpora (e.g., Tranco benign domains @lepochat2019tranco paired with verified phishing feeds) is mandatory before deployment.
+ *Small sample size:* With only 12 validation rows per seed, a single sample flip shifts accuracy by 8.3 percentage points; hence we emphasize BCE loss, variance across seeds, and entropy alongside thresholded accuracy.
+ *Residual GRU padding traversal:* Masked mean/max pooling excludes `<pad>` outputs, yet the backward GRU pass still reads trailing pad tokens prior to real tokens.
+ *Optional-dependency parity:* `onnx`, `onnxruntime`, `shap`, `lime`, `ydata-profiling`, and `pip-audit` are unavailable in this offline sandbox, so end-to-end ONNX Runtime parity and INT8 quantization benchmarks remain pending.
+ *Legacy artifacts:* `artifacts/models/model.pt` and `model.onnx` remain pre-upgrade `v1` files; `load_model()` explicitly rejects incompatible `arch_version` values to prevent silent mis-loading.

= Conclusion

We presented a research-driven audit and upgrade of *LightPhishAI* (`v0.2.0` $arrow.r$ `v0.3.0`), reducing total parameters by 32.7% (`365,764` $arrow.r$ `246,308`), shrinking the image encoder by 73.6% (`258,048` $arrow.r$ `68,128`), achieving a sub-megabyte checkpoint (`0.971 MB`), and lowering mean CPU latency to `11.362 ms` (`9.804 ms` p50). Critically, our experiments caught and fixed two real failure modes—`v0.2.0` attention collapse ($H < 0.001$ nats) and tiny-batch `BatchNorm2d` failure (`img_only` acc `0.528`)—delivering `1.000` accuracy, `0.0464 ± 0.0216` loss, and `H = 1.038 ± 0.038` nats (`1.092 ± 0.005` with pure entropy regularization) across 3 seeds.

Future work prioritizes: (1) curating a large, temporally split, domain-grouped real phishing dataset anchored on Tranco @lepochat2019tranco; (2) head-to-head benchmarking against drop-in TinyBERT @jiao2020tinybert and MobileNetV2 @sandler2018mobilenetv2 encoders; (3) INT8 quantization and ONNX Runtime latency profiling on ARM/edge devices; (4) `pack_padded_sequence` or ONNX-safe masked backward GRU updates; and (5) multi-modal token-level and Grad-CAM visual explanations.

= Acknowledgment
The authors thank contributors and reviewers for feedback on the LightPhishAI codebase. *(Insert funding or institutional acknowledgment here if applicable.)*
