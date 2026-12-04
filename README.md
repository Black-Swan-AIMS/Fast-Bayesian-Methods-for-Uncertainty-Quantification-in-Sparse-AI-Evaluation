# aims_beta_modelprior_k2

Upload `aims_beta_modelprior_k2.zip` directly to AIMS/Codabench. `model.py` is at the ZIP root.

Research Brier ALC reference: **0.200249932**, 79 pairs/42 benchmarks/eight seeds, reused exploratory public panel.

The deployable prior is fitted once to all permitted source families. The research score used family-held-out priors, so it is a validation reference, not a measured score for this final all-source fit.

Python standard library only. No GPU, network, credentials, model prefetch or package installation required. Default random acquisition is preserved by omitting labeling.py.

Only acquired labels matching the complete supplied subject configuration and anonymous benchmark ID are used. The original18 model has global/length/metadata-presence groups, prior means .25/.5/.75, strengths2/8 and exact predictive-likelihood posterior-odds updating before counts.
