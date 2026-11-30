# Response to Reviewers

**Manuscript:** sensors-4688906 — *Joint Detection and Azimuth Estimation of UAVs Using MEMS Microphone Arrays and Multi-Task Deep Learning: From Simulation to Real-World Recordings*

**Decision:** Major revision. We thank all three reviewers for a careful and constructive assessment. We have revised the manuscript substantially and, importantly, we have re-examined the underlying code and experiments rather than only editing text. This process uncovered several genuine defects that we have corrected; the reported results have been regenerated accordingly and every number in the revised manuscript is produced by the released code. Below we address each point. A summary of the most consequential changes is given first.

## Summary of the major changes

1. **We found and fixed a real implementation defect in the "dynamic uncertainty weighting."** In the original code the two log-variance parameters were constructed *after* the optimizer and were therefore never updated; the nominal dynamic scheme was in fact static equal weighting with a global 0.5 scale. We moved the parameters into the optimizer, verified that they now update (final log-variances −2.76 and +0.94), and reran all experiments. The repaired dynamic rule still does **not** improve peak azimuth accuracy over fixed equal weighting (7.50° vs 5.62° at −5 dB). We therefore no longer claim that dynamic weighting is more accurate; its value is stated honestly as removing the manual weight search. The manuscript no longer claims that joint training is the primary source of the accuracy gain.

2. **We added properly trained single-task references.** The previous "detection-only"/"localization-only" rows used an *untrained* output head. We added Solo-Det and Solo-Loc networks trained individually from the same initialization. With these correct references, single-task localization (5.95°) matches or slightly exceeds the joint model (7.50°), and single-task detection matches it exactly (Pd 1.00 / Pfa 0.00). We report this openly.

3. **We corrected the training/evaluation mismatch and the delay model.** The regression loss is now a masked 180°-periodic circular L1 (negative samples no longer receive an artificial 0° target), and the simulated inter-microphone delays are now fractional (frequency-domain phase ramp) instead of rounded to integer samples, consistent with the continuous-delay CRB model.

4. **We added a paired benchmark and an honest SOTA comparison.** GCC-PHAT, SRP-PHAT, MUSIC and the network are now evaluated on *identical* Monte Carlo samples (same SNR, same signal, same noise). Paired t-tests and a non-paired Welch test are reported. MUSIC is included as a diagnostic subspace baseline; it is in fact the most accurate method under the idealized single-tone simulation, and we state this explicitly and discuss the conditions under which the comparison is and is not representative.

5. **We redefined the real-data task as 180° azimuth-axis estimation and disclosed the folded-error limitation.** The reported 18.05° is a 180°-folded error; unfolded to the full 360° circle it is approximately 78–103°, because 68 of 163 recordings have true azimuths in (180°,360°] while predictions lie entirely in [0,180). We now present this openly: the folded numbers characterize only the 180° axis, while full-circle capability is reported separately. In a v3-architecture re-run, training with unfurled 360° labels and a 360° circular loss reduces full-circle MAE from 138.4° to 31.9° (predictions span [84°,267°]), at the cost of a higher folded error (24.4° versus 19.09° in that re-run); this result remains in-sample.

6. **We clarified the 6-channel vs 28-channel architecture.** These are two separately trained networks, not a weight-reused adapter; the description in Fig. 1, the methods and the contribution list now state this precisely.

All line references below are to the revised manuscript.

**Editorial checklist notes.** (I) References: all 24 bibliography entries are cited in the revised text, and each is directly relevant to the claim it supports (classical TDOA/DOA baselines, subspace methods, learned DOA estimators, multi-task loss weighting, MEMS microphone array non-idealities, drone acoustics, and the two public corpora); two entries were added to support the MEMS-impairment and GradNorm statements, and the full list was re-verified for relevance and citation completeness. (II) Highlighted changes: a marked-up version of the manuscript, generated with latexdiff against the originally submitted version, is uploaded alongside the clean revised file; additions are shown in blue and deletions in red strike-through, including the rewritten abstract. (III) Cover letter and point-by-point response: the accompanying cover letter summarizes the revision in three groups and provides a reviewer-to-response index; the present document supplies point-by-point replies to all 32 numbered comments (R1-1–R1-12; R2-M1–M7, minor 1–7, questions, and recommendation; R3-1–R3-4). (IV) Reviewer-recommended references: none of the three reviewers recommended specific references. The modern learned localizers mentioned by Reviewer 3 (DOA-Net, SS-CNN, and transformer-based estimators) were already cited and are now discussed explicitly in the introduction and related work; MUSIC is added as a diagnostic subspace-based comparison on the same paired samples, but it does not replace a like-for-like evaluation of those learned localizers, which we explain and defer. (V) Comment not fully addressable: Reviewer 3's request for a new field trial with our own MEMS hardware is beyond the scope and resources of this revision; the detailed rationale and the mitigations we adopted instead (two public real-world corpora, explicit disclosure of what they do and do not validate, and field deployment stated as future work) are given in the appeal paragraph of the cover letter and in the point-by-point response to Comment R3-2.

## Additional innovation-suggestion experiments (new in this revision)

We add a consolidated response to the seven experiments requested in the innovation-suggestion list; all of them are now reported in the manuscript, with unfavourable findings stated explicitly.

1. **Geometry-encoding ablation (what we did + result + location).** We ran a controlled paired ablation of the 3-D coordinate encoder in the 28-channel GCC-PHAT network (same seed, data, and initialization; 600 paired trials at −5 dB). Removing the encoder raises MAE from 2.25° ± 1.79° to 2.95° ± 2.30°, a paired increase of +0.70° (95% CI [0.526°, 0.870°]; paired t = 7.96, p < 1e−14; 5000-label permutation p < 2e−4), i.e. the encoder cuts error by about 31%. Scope caveat: the six-element ULA raw-waveform network has no such encoder, so the ablation applies only to the 28-channel network. **Location: Section 4.4.**

2. **Full 360° retraining (what we did + result + location).** We removed the modulo-180° folding, trained with unfurled 360° labels and a 360° circular loss, and report both metrics. In a v3-architecture re-run, full-circle MAE drops from 138.4° to 31.9° (p = 1e−40) and predictions span [84°, 267°], confirming that the back half of the circle is represented; the 68 segments with ground truth above 180° have 37.3° full-circle error. The trade-off is explicit: folded MAE rises from 19.09° to 24.4° in that re-run, and the result remains in-sample. **Location: Section 7 folded-error disclosure and the Conclusion.**

3. **MEMS impairment simulation (what we did + result + location).** Cached-weight replay with paired t-tests and Holm correction shows significant degradation for dead channels (all eight microphones, +0.44° to +2.07°, worst mic1 1.65°→3.73°), geometry calibration error (σ = 0.002/0.005/0.010 m: +0.146/+0.646/+1.736°), and 10-dB self-noise (+0.191°, Holm p = 7.5e−3). Twenty-dB self-noise (Holm p = 0.67) and constant per-channel gain (σ_g = 0.05/0.10/0.20, MAE 1.653470° in all rows, Δ ≈ 4e−10°) are not significant. The gain insensitivity follows from PHAT whitening plus feature-map normalization and is **not** learned-network robustness; the test covers only frequency-flat, time-invariant multiplicative gain, not frequency-selective/time-varying gain, channel phase mismatch, or ADC saturation. **Location: Section 7 conclusion and the future-work list.**

4. **IDMT background-stitching / cross-domain detection (what we did + result + location).** Because IDMT has no native negatives, we paired its 4890 drone-positive windows with 861 WSU no_drone background windows (5751 scored windows). AUC is 0.998 (Hanley–McNeil 95% CI [0.9974, 0.9991]), but this is explicitly an exploratory cross-domain result: the negatives are WSU ambient recordings, not IDMT-native background, 63.5% of positives score exactly 1.0 versus a median 0.565 for negatives, and the near-perfect separation may partly reflect the domain gap. The default γ = 0.5 transfers badly (Pfa = 0.541); NP recalibration gives Pd = 0.9939 at Pfa = 0.05 (γ* = 0.9428) and Pd = 0.9843 [0.9804, 0.9874] at Pfa = 0.01 (γ* = 0.9834). **Location: Section 7, IDMT detection note.**

5. **WSU unfolded-error comparison (what we did + result + location).** We recomputed folded-to-unfolded errors for the classical baselines: test1 GCC-PHAT 44.51°→88.98° and SRP-PHAT 37.46°→105.33°; test2_drone GCC-PHAT 45.37°→90.07° and SRP-PHAT 45.39°→79.78°. We compare these qualitatively, not numerically, with the IDMT end-to-end 360° result of 31.9°, because post-hoc unfolding of a folded-label classical estimator and unfurled-label retraining are different mechanisms. **Location: Section 7, WSU subsection.**

6. **Epoch-sensitivity correction (what we did + result + location).** We reran both schemes on the same paired 600-trial V4 test set: dynamic 6.80°→4.20° and fixed λ = 1 4.97°→4.24° from 20 to 30 epochs. We explicitly warn that these V4 numbers use a controlled paired RNG state and are not comparable in absolute value to the V3 figures of Table I (identical weights can give 7.741° versus 7.499° under different RNG states); only the 20-to-30-epoch trend is compared. The earlier, mis-attributed 5.62°→5.54° claim was removed. **Location: Section 6.1.**

7. **Dynamic-weighting mechanism (what we did + result + location).** We traced the learned log-variances: (−2.76, +0.94) at epoch 20 → (−3.79, +1.27) at epoch 30, with precision weights (15.8, 0.39) → (44, 0.28). As L_cls collapses toward zero while L_reg remains around 5–6, Kendall's rule progressively upweights the near-zero-loss detection task; this explains the observed dependence on training budget and reinforces our conclusion that dynamic weighting buys no accuracy advantage over fixed equal weighting. **Location: Section 6.1 (with the epoch-20 weights also summarized in Section 6.2).**

## Response to Reviewer 1 Comments

### 1. Summary

Thank you very much for taking the time to review this manuscript. Please find the detailed responses below and the corresponding revisions/corrections highlighted in the re-submitted files.

We thank the reviewer for a careful and technically precise assessment. Rather than only editing text, we re-examined the underlying code and experiments; this uncovered genuine defects that we have corrected, and all reported results have been regenerated by the released code. The 12 points raised are addressed below, including the 180°-folded error metric, the training/evaluation loss mismatch, the untrained-head ablation references, and the in-sample nature of the real-data result. Several unfavourable findings are stated explicitly: the corrected peak azimuth error is 7.50° at −5 dB (the earlier 5.28° came from the old protocol), single-task localization of 5.95° matches or slightly exceeds the joint model's 7.50°, and dynamic weighting does not improve accuracy over fixed equal weighting.

### 2. Questions for General Evaluation

| Question | Reviewer's Evaluation | Response and Revisions |
| --- | --- | --- |
| Does the introduction provide sufficient background and include all relevant references? | Yes | Please see our point-by-point responses below. |
| Are all the cited references relevant to the research? | Yes | Please see our point-by-point responses below. |
| Is the research design appropriate? | Must be improved | Please see our point-by-point responses below. |
| Are the methods adequately described? | Must be improved | Please see our point-by-point responses below. |
| Are the results clearly presented? | Can be improved | Please see our point-by-point responses below. |
| Are the conclusions supported by the results? | Must be improved | Please see our point-by-point responses below. |

*Note: the evaluations below are summarized from the reviewers’ written comments; the original form selections were not included in the review report provided to the authors. Please cross-check against the submission system before resubmission.*


### 3. Point-by-point response to Comments and Suggestions for Authors

Reviewer comments are summarized below by topic; please refer to the original review report for the verbatim wording.

**Comments 1: R1-1. Azimuth-error metric / 180° folding physical consistency.**

**Response 1:** We agree the metric must be explicit. For the 6-element ULA at broadside elevation the source direction is parameterized by azimuth over [0°,180°); we now define the reported error as a **180°-folded azimuth-axis error**, min(|Δ| mod 180°, 180° − |Δ| mod 180°), and state its chance level (45° folded, 90° on the full circle) in Sec. "Metrics". We do not claim the ULA distinguishes front from back. The training loss was previously linear L1 in degrees while evaluation used the circular metric — a genuine inconsistency. We replaced training with a masked 180°-periodic circular L1, so training and evaluation now use the same geometry. The 5.28° figure was from the old protocol; the corrected protocol gives 7.50° at −5 dB (Table I). No dataset result relies on equating 0° and 180° without disclosure: the real-data folded/unfolded distinction is now stated explicitly (see R1-2 and our response to Reviewer 2, Major 2).

**Comments 2: R1-2. Front–back ambiguity for the 3-D IDMT and WSU arrays must follow from geometry.**

**Response 2:** We agree and thank the reviewer for this important point. We replaced the imprecise "mirror ambiguity about the array plane" wording. More importantly, we audited the actual predictions: of the 163 IDMT segments, 68 have true azimuth in (180°,360°], yet every prediction lies in [0,180). The reported 18.05° is a folded error; the unfolded full-circle error is ≈78–103° depending on the segment-level aggregation convention. We now disclose this in a dedicated "Folded-error disclosure" paragraph, state that the task is **180° azimuth-axis estimation** rather than full-circle DOA, and give a concrete example (the segment group Phantom4-static-flight-02 has a folded MAE of 9.76° but an unfolded error near 171°, i.e., an almost complete front/back reversal). We no longer infer full-circle ability from the folded metric; instead, a companion v3-architecture re-run with unfurled 360° labels reduces full-circle MAE from 138.4° to 31.9° (the 68 back-half segments have 37.3° full-circle error), while folded MAE rises from 19.09° to 24.4°—an honest trade-off that is still an in-sample estimate. We also note the model could in principle output values outside [0,180) — its final layer has no clamp — so this is a consequence of the folded training targets, not a hard output constraint.

**Comments 3: R1-3. DOA regression loss included drone-absent samples with artificial 0° target.**

**Response 3:** Confirmed and fixed. Negative samples were assigned label 0° and entered the regression loss. The regression term is now masked to drone-present samples only (masked circular L1), and we verified the mask numerically. The single-task and all multi-task variants were rerun under the corrected loss.

**Comments 4: R1-4. Ablation did not compare against properly trained single-task networks.**

**Response 4:** Confirmed and fixed. The old detection-only/localization-only rows used untrained output heads. We added Solo-Det and Solo-Loc trained from the same seed and initialization, and report them as the correct references. The result is stated honestly: with proper single-task training, localization is 5.95° versus 7.50° for the joint model, and detection is identical (Pd 1.00 / Pfa 0.00). We removed the claim that joint training is necessary or the main source of gain; the untrained-head rows are retained only as diagnostic ablations and clearly labelled as such.

**Comments 5: R1-5. Synthetic scenario too simple (single AM tone, Gaussian noise); MEMS non-idealities absent.**

**Response 5:** This is a valid limitation. We have (a) strengthened the honesty statement in the Introduction and Conclusion that the main results come from idealized simulation and third-party public recordings, not from measurements with our own MEMS hardware, with all MEMS-specific impairments (self-noise, sensitivity mismatch, channel failure, geometry error) explicitly listed as future work; and (b) retained the real-corpus experiments as the evidence for conditions beyond the ideal simulation. We did not fabricate a broadband/non-stationary simulation study; we now state the scope of the evidence plainly rather than implying broader robustness. We have, however, added a companion MEMS-impairment simulation with paired/Holm statistics; see item 3 of the consolidated "Additional innovation-suggestion experiments" section above.

**Comments 6: R1-6. Delay implementation vs CRB consistency; fractional delays needed.**

**Response 6:** Confirmed and fixed. Delays were previously rounded to integer samples with circular roll. We implemented linear fractional delays via a zero-padded frequency-domain phase ramp and applied them consistently in all simulated experiments. We also changed the CRB wording: Eq. (3) is now described as a narrowband broadside RMSE-type reference, not a lower bound on angle-averaged MAE — the CRB bounds the variance/RMSE of unbiased estimators at a single angle, and the AM signal is treated as narrowband (sideband power small). We do not claim the estimator "approaches" the bound.

**Comments 7: R1-7. Classical and network baselines must share SNRs, samples and Monte Carlo realizations.**

**Response 7:** We added a fully paired benchmark: for every SNR, one set of 600 trials generates a single (azimuth, signal, noise) realization shared by the network, GCC-PHAT, SRP-PHAT and MUSIC. At −5 dB the paired mean differences are 36.90° (network vs GCC, t=−32.8, p≈1.2e−135) and 42.22° (network vs SRP, t=−35.0, p≈7.2e−147), with 95% CIs excluding zero. We also report a non-paired Welch test for the Table I comparison (diff 38.90°, 95% CI [31.91°,45.89°], p≈2e−16). We are explicit about which test is paired and which is not.

**Comments 8: R1-8. IDMT fine-tuning on the same 163 recordings; need grouped holdout.**

**Response 8:** The in-sample nature of the 18.05° figure was already disclosed in five places in the original manuscript; we retained and strengthened that disclosure. We verified that the evaluation azimuths come from the onboard GPS/pose CSV accompanying each recording — data that would be available at deployment — and are used only as evaluation ground truth and fine-tuning targets, never as network input, so this is not input leakage. We added a per-flight error decomposition (8 flights; flight prefix and segment counts given in the revised results and in the released CSV). We state plainly that a held-out number requires re-fine-tuning within a flight-grouped split and is left as future work; we do not present 18.05° as a generalization estimate.

**Comments 9: R1-9. Real-world joint detection not demonstrated.**

**Response 9:** We agree. The WSU experiment evaluated only classical energy and SRP-power detectors; the learned detection head was never run on real background negatives, and IDMT has no negatives. We have rewritten the relevant claims so that WSU supports only "classical-baseline external validation and classical detection ROC", and we state that real false-alarm performance of the learned detector remains unvalidated. We include Hanley–McNeil confidence intervals for the WSU AUCs (test1 energy 0.669, CI [0.605,0.733]; test1 SRP 0.528, CI [0.451,0.605], not significant; test2/combined ≈0.5) with an explicit caveat that 0.1 s adjacent frames are strongly correlated and the 54 test1 background frames lie within 5.3 s of one recording, so the nominal CIs are optimistic. We do not claim robust real detection performance. We additionally report a cross-domain exploratory detection test using WSU ambient negatives (item 4 of the consolidated section above), explicitly not a same-domain detection claim.

**Comments 10: R1-10. Geometry-aware frontend: how mean-pooled coordinate encoding preserves GCC-channel/pair association.**

**Response 10:** We revised the methods description. The 28 GCC-PHAT channels correspond one-to-one to the 8·7/2 = 28 microphone pairs (i<j, lexicographic), and each channel is convolved along the lag axis so a per-pair TDOA peak is learned before any pooling. The mean-pooled coordinate vector is a global *condition* appended to the fused features, not a replacement for the per-pair channels; the pair-to-channel association is therefore carried by the input channels themselves, while the geometry vector provides an array-shape conditioning signal. We clarified this distinction in the text and added preprocessing details (coordinate units, pair ordering, lag sign convention, resampling/anti-aliasing, per-window normalization). A controlled ablation of this geometry encoder is now reported in Section 4.4 and item 1 of the consolidated section above.

**Comments 11: R1-11. Dynamic weighting similar to fixed; advantage is avoiding tuning.**

**Response 11:** We agree and now state this directly. After repairing the implementation, dynamic weighting (7.50°) did not beat fixed λ=1.0 (5.62°); its stated value is that it needs no manual λ search. The contribution list and conclusion were rewritten accordingly. We also traced the learned log-variance drift and added a paired epoch-sensitivity experiment (items 6–7 of the consolidated section above; Section 6.1), which explains why the dynamic result is training-budget dependent.

**Comments 12: R1-12. Use "MEMS microphone array" carefully.**

**Response 12:** We agree. The title retains MEMS as the sensing modality of interest, but the Introduction and Conclusion now explicitly state that the reported results are from ideal simulation and third-party public recordings, not from our own MEMS hardware, and that hardware-level validation is future work.

## Response to Reviewer 2 Comments

### 1. Summary

Thank you very much for taking the time to review this manuscript. Please find the detailed responses below and the corresponding revisions/corrections highlighted in the re-submitted files.

We thank the reviewer for raising fundamental issues about the architecture description, the angular loss, the validation design, the classical benchmark and the CRB comparison. We have clarified that the 6-channel and 28-channel models are two separately trained networks rather than a weight-reused adapter, replaced the regression loss with a masked 180°-periodic circular L1, disclosed the in-sample nature of the IDMT result, added a fully paired benchmark with paired t-tests and a non-paired Welch test, and relabelled Eq. (3) as a narrowband broadside RMSE-type reference. The seven major comments, seven minor comments, questions for the authors and the recommendation are addressed point by point below.

### 2. Questions for General Evaluation

| Question | Reviewer's Evaluation | Response and Revisions |
| --- | --- | --- |
| Does the introduction provide sufficient background and include all relevant references? | Yes | Please see our point-by-point responses below. |
| Are all the cited references relevant to the research? | Yes | Please see our point-by-point responses below. |
| Is the research design appropriate? | Must be improved | Please see our point-by-point responses below. |
| Are the methods adequately described? | Must be improved | Please see our point-by-point responses below. |
| Are the results clearly presented? | Can be improved | Please see our point-by-point responses below. |
| Are the conclusions supported by the results? | Must be improved | Please see our point-by-point responses below. |

*Note: the evaluations below are summarized from the reviewers’ written comments; the original form selections were not included in the review report provided to the authors. Please cross-check against the submission system before resubmission.*


### 3. Point-by-point response to Comments and Suggestions for Authors

Reviewer comments are summarized below by topic; please refer to the original review report for the verbatim wording.

#### Major comments

**Comments 1: R2-M1. Network architecture vs simulation-to-real pipeline (6 channels vs 28×61 GCC-PHAT).**

**Response 1:** The reviewer is correct that the text was unclear. There is no adapter and no reuse of the 6-channel weights: we use **two separate networks**. The simulation/Table I uses JointDetDOANetRaw (Conv1d(6,32) on raw 6×2048 waveforms). The real-data branch uses a separately constructed JointDetDOANet with a 28×61 GCC-PHAT input and Conv1d(28,32), pretrained on corrected simulation and then fine-tuned on IDMT. Their first layers have different shapes and cannot share weights. We rewrote Fig. 1 and its caption, the methods, the contribution list and the conclusion to state this precisely, and removed the "same backbone reused / zero-shot transfer of the same weights" wording. The "zero-shot" experiment means the GCC network trained on corrected simulation was applied to real recordings before fine-tuning — not that the 6-channel network was applied to 28-channel inputs.

**Comments 2: R2-M2. Training loss (linear L1 in degrees, [0°,180°)) vs circular evaluation.**

**Response 2:** Confirmed and fixed. Training now uses a masked 180°-periodic circular L1, matching the circular evaluation metric; we also state what happens to out-of-range predictions (the folded metric wraps them; the head itself is unbounded).

**Comments 3: R2-M3. IDMT fine-tuning is not independent validation.**

**Response 3:** Addressed in detail under R1-8. We retained the in-sample disclosure, added a per-flight decomposition, stated the grouped-split requirement, and clarify that the azimuth ground truth is deployment-available sensor data and not an input leak.

**Comments 4: R2-M4. Detection branch not tested on real background recordings.**

**Response 4:** Addressed under R1-9. We scaled down the claim: real detection of the learned head is not demonstrated; WSU results concern classical detectors only.

**Comments 5: R2-M5. Synthetic scenario too narrow for robustness claims.**

**Response 5:** Addressed under R1-5. We narrowed the claims and explicitly list the missing conditions (wind, reverberation, varying rotor speed, multiple UAV models, Doppler, non-stationary noise, MEMS non-idealities) as future work. See also the new MEMS-impairment and cross-domain detection experiments in items 3–4 of the consolidated section above.

**Comments 6: R2-M6. Classical benchmark unbalanced and incomplete.**

**Response 6:** We addressed this on three fronts: (i) a fully paired benchmark with identical samples and paired t-tests (R1-7); (ii) a non-paired Welch test on the Table I numbers (diff ≈38.9°, CI [31.9°,45.9°], p≈2e−16) to show the gap is not an artefact of independent draws; (iii) MUSIC as a subspace method not based on PHAT whitening, included as a diagnostic comparison. We also note that in our model GCC/SRP are near chance at essentially all SNRs because the 800 Hz carrier period (20 samples) is much longer than the maximum inter-element delay (~3.7 samples), producing a narrowband TDOA ambiguity — refined PHAT/SRP with sub-sample peak interpolation does not change this, so the failure is a property of the narrowband signal model. We state that this diagnostic limits how far the classical comparison should be generalized. Detection operating points are now discussed separately from localization, and Pfa is reported for both classical and learned detectors.

**Comments 7: R2-M7. CRB comparison mixes incomparable quantities.**

**Response 7:** We agree on all three sub-points and revised the text. Eq. (3) is now labelled a narrowband broadside RMSE-type reference at θ=90°, not a bound on angle-averaged MAE. We state that the CRB constrains variance/RMSE of unbiased estimators, that it diverges at endfire so a full angular average is unbounded, and that the single-carrier expression is a narrowband approximation to the AM waveform (sideband power small). We removed "approaching the bound" language.

#### Minor comments

**Comments 8: Lreg masking for noise-only samples.**

**Response 8:** fixed (masked circular L1).

**Comments 9: Fractional-delay method.**

**Response 9:** frequency-domain phase ramp with zero padding; used consistently in all simulated experiments; stated in Methods.

**Comments 10: Fig. 3 per-model counts and uncertainty.**

**Response 10:** segment counts are Mavic 32, Phantom4 115, Align 16; these are now stated, with the caution that the 16-alignment result rests on few recordings.

**Comments 11: WSU AUC confidence intervals and temporal correlation.**

**Response 11:** Hanley–McNeil CIs added with the frame-correlation caveat (R1-9).

**Comments 12: Preprocessing details.**

**Response 12:** added (coordinate units, 28-channel pair ordering, lag sign, 48→16 kHz polyphase anti-alias filtering, per-window normalization).

**Comments 13: Code for IDMT fine-tuning and WSU processing, splits and seeds.**

**Response 13:** the released repository contains the real-data evaluation and fine-tuning routines (in `drone_acoustic_joint.py`, `--mode real`) and the WSU classical evaluation script (`wsu_eval.py`). The fixed seeds and the segment-level organization of the IDMT corpus are documented in the README and in the code; the 163 recordings are used as one 30-window-per-segment set, and we state explicitly that a flight-grouped split is required for a generalization estimate.

**Comments 14: Computational cost for the 28×61 frontend.**

**Response 14:** the two networks have different costs. The six-channel raw-waveform network has 36,078 parameters and about 11.47 M MAC (22.9 MFLOPs) per forward pass, as reported in the manuscript. The separately trained 28-channel GCC-PHAT network has 24,618 parameters and about 0.314 M MAC (0.629 MFLOPs) for its forward pass, i.e. it is substantially smaller. We stress that this figure covers the learned network only; the GCC-PHAT frontend is a fixed, non-parametric FFT-based preprocessing stage with its own (non-learned) computational cost, which is not included in the 0.629 MFLOPs. We have added this clarification to the manuscript rather than reusing the 6-channel figure for both networks.

#### Questions for the authors

**Comments 15: Questions for the authors.**

**Response 15:** Answered respectively in R2-M1 (tensor shapes and first-layer configurations; the simulated training data is raw waveforms, not GCC features), R2-M2 (circular loss adopted), R2-M3/R1-8 (grouped holdout rationale), R2-M4/R1-9 (real negative detection), and R2-M7 (CRB derivation and assumptions).

#### Recommendation

**Comments 16: Recommendation.**

**Response 16:** We have addressed the input-dimension discrepancy through an explicit two-network description, disclosed the in-sample nature of the real-data result and clarified the detection evidence, and corrected the angular loss, false-alarm statistics and CRB comparison.

## Response to Reviewer 3 Comments

### 1. Summary

Thank you very much for taking the time to review this manuscript. Please find the detailed responses below and the corresponding revisions/corrections highlighted in the re-submitted files.

We thank the reviewer for four constructive suggestions. We added a geometry schematic of the testbed, explained that a new field trial with our own hardware is beyond the scope of this revision while disclosing precisely what the two public real-world corpora do and do not validate, added MUSIC as a subspace-based reference on the same paired samples, and adjusted the subplot proportions of the SNR panel (Fig. 2 in the original submission, now Fig. 3 in the revised manuscript) without changing any data or curves. Each point is addressed below.

### 2. Questions for General Evaluation

| Question | Reviewer's Evaluation | Response and Revisions |
| --- | --- | --- |
| Does the introduction provide sufficient background and include all relevant references? | Must be improved | Please see our point-by-point responses below. |
| Are all the cited references relevant to the research? | Can be improved | Please see our point-by-point responses below. |
| Is the research design appropriate? | Must be improved | Please see our point-by-point responses below. |
| Are the methods adequately described? | Can be improved | Please see our point-by-point responses below. |
| Are the results clearly presented? | Can be improved | Please see our point-by-point responses below. |
| Are the conclusions supported by the results? | Can be improved | Please see our point-by-point responses below. |

*Note: the evaluations below are summarized from the reviewers’ written comments; the original form selections were not included in the review report provided to the authors. Please cross-check against the submission system before resubmission.*


### 3. Point-by-point response to Comments and Suggestions for Authors

Reviewer comments are summarized below by topic; please refer to the original review report for the verbatim wording.

**Comments 1: R3-1. Add a geometry schematic of the testbed.**

**Response 1:** Added a TikZ schematic in the system-model section showing the 6-element ULA (d=0.08 m, element indices, azimuth definition, broadside) and the 8-element cubic array with coordinate axes, with a caption stating it is schematic and that experiments use the measured coordinates.

**Comments 2: R3-2. Conduct a real field trial.**

**Response 2:** We thank the reviewer but a new field trial with our own hardware is beyond the scope of this revision. We have instead (a) used two public real-world corpora (Fraunhofer IDMT and WSU), (b) disclosed precisely what they do and do not validate, and (c) stated field deployment with the proposed MEMS hardware explicitly as future work. We have narrowed the claims accordingly rather than implying a field validation we did not perform.

**Comments 3: R3-3. No direct comparison with a modern UAV localization algorithm.**

**Response 3:** We added MUSIC as a subspace-based DOA reference evaluated on the same paired samples. We also explain why learned DOA methods (DOA-Net, SS-CNN, transformer estimators) are discussed but not re-evaluated: they require different inputs (phase spectra / spatial pseudo-spectra) and separate training budgets, so a direct comparison would not be like-for-like. MUSIC is presented as a diagnostic comparison and its superior accuracy under the ideal narrowband single-source assumption is reported honestly.

**Comments 4: R3-4. Figure 2 text-to-plot proportions improper.**

**Response 4:** We adjusted the subplot width/height of the SNR panel (Fig. 2 in the original submission, now Fig. 3 in the revised manuscript) for balanced proportions; no data or curves were changed.

## English language and figures

All three reviewers flagged figures and tables. We redrew the architecture and geometry figures, adjusted the SNR panel proportions (Fig. 2 in the original submission, now Fig. 3), added the paired-benchmark and per-flight tables, and carefully checked all captions and numerical consistency. The manuscript was proofread for English; remaining language polish will be handled during production.

## Closing statement

Every numerical claim in the revised manuscript is generated by the released code and can be reproduced with a single command (`--mode simv3` for the simulation, plus the paired-benchmark and real-data scripts). We have chosen to report several unfavourable findings explicitly — the dynamic-weighting implementation defect, the lack of a measurable joint-training gain, the near-random classical baselines under the narrowband model, MUSIC outperforming the learned estimator, the folded real-data error, and the trade-off between folded and full-circle accuracy after 360° retraining — in preference to presenting a more favourable but less accurate account. We believe this makes the contribution clearer: the durable elements are the geometry-aware frontend (supported by a controlled ablation) with real-array adaptation, the paired and statistically tested evaluation, the NP threshold with explicit cross-domain recalibration caveat, and the honest characterization of what the learned model does and does not gain.
