# The stage-2 head refitted to each detector

Section 5.5: the stage-2 head refitted to each strong detector (bench <m>+h10f-rf) against the final head
attached as is (<m>+h10f) and against ReGlean. Units as in Table 2 (ADBench: datasets, OddBench and OvRBench: files,
'All' = the 1,502 units pooled), bench seeds 0-2, complete files only. (a) refit - fixed, (b) ReGlean - refit: mean
[95% bootstrap], one-sided sign-flip permutation p for (b) > 0, Holm over the detectors present.

| Detector | units | + fixed head / + refitted head | (a) refit − fixed | (b) ReGlean − refit | Holm p (b) | (b) ADBench | (b) OddBench | (b) OvRBench |
|---|---|---|---|---|---|---|---|---|
| kNN | 1502 | 0.768 / 0.761 | **-0.008 [-0.010, -0.005]** | **+0.018 [+0.014, +0.021]** | 0.0002 | **+0.011 [+0.003, +0.019]** | **+0.021 [+0.016, +0.026]** | **+0.015 [+0.011, +0.019]** |
| DTE-NP | 1502 | 0.771 / 0.763 | **-0.008 [-0.010, -0.007]** | **+0.015 [+0.012, +0.018]** | 0.0002 | **+0.009 [+0.002, +0.017]** | **+0.019 [+0.015, +0.024]** | **+0.012 [+0.008, +0.016]** |
| TACTIC | 1502 | 0.771 / 0.772 | **+0.001 [+0.000, +0.002]** | **+0.006 [+0.003, +0.009]** | 0.0002 | +0.006 [-0.005, +0.017] | **+0.009 [+0.004, +0.013]** | **+0.004 [+0.000, +0.008]** |
| OutFormer | 1502 | 0.768 / 0.769 | **+0.001 [+0.000, +0.001]** | **+0.009 [+0.007, +0.012]** | 0.0002 | +0.000 [-0.006, +0.006] | **+0.011 [+0.007, +0.015]** | **+0.009 [+0.006, +0.012]** |
