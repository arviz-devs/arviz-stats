<a id="v1.4.0"></a>
# [v1.4.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.4.0) - 2026-12-21

## What's Changed

### New Features

* Add textual version of plot_ppc_pit and plot_loo_pit by [@aloctavodia](https://github.com/aloctavodia) in [#484](https://github.com/arviz-devs/arviz-stats/pull/484)
* Add `lfo_score` for CRPS and SCRPS with LFO-CV by [@jordandeklerk](https://github.com/jordandeklerk) in [#520](https://github.com/arviz-devs/arviz-stats/pull/520)
* Reuse the stored approximation in `update_subsample` by [@jordandeklerk](https://github.com/jordandeklerk) in [#566](https://github.com/arviz-devs/arviz-stats/pull/566)
* Add pointwise log-likelihoods for non-factorized models by [@jordandeklerk](https://github.com/jordandeklerk) in [#577](https://github.com/arviz-devs/arviz-stats/pull/577)
* Improve uniformity test for rank plot by [@aloctavodia](https://github.com/aloctavodia) in [#585](https://github.com/arviz-devs/arviz-stats/pull/585)
* Warn in `compare` when models have different observed data by [@jordandeklerk](https://github.com/jordandeklerk) in [#587](https://github.com/arviz-devs/arviz-stats/pull/587)
* Accept DataArray weights in `loo_pit` by [@jordandeklerk](https://github.com/jordandeklerk) in [#603](https://github.com/arviz-devs/arviz-stats/pull/603)
* Derive scientific-notation precision from MCSE in summary by [@dhrubchatterjee16-lang](https://github.com/dhrubchatterjee16-lang) in [#604](https://github.com/arviz-devs/arviz-stats/pull/604)
* Allow pre-computed stats dictionary in diagnose by [@sheikhayaan](https://github.com/sheikhayaan) in [#550](https://github.com/arviz-devs/arviz-stats/pull/550)


### Maintenance and bug fixes

* Follows posterior Pareto tail behaviour and warnings by [@aloctavodia](https://github.com/aloctavodia) in [#463](https://github.com/arviz-devs/arviz-stats/pull/463)
* Fix mode with skipna and few non-NaN values by [@anishmehta24](https://github.com/anishmehta24) in [#468](https://github.com/arviz-devs/arviz-stats/pull/468)
* Fix half-sample window in mode by [@anishmehta24](https://github.com/anishmehta24) in [#467](https://github.com/arviz-devs/arviz-stats/pull/467)
* Fix draw_axis=0 when chain_axis is None by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#469](https://github.com/arviz-devs/arviz-stats/pull/469)
* Fix qds hanging when all quantiles are equal by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#470](https://github.com/arviz-devs/arviz-stats/pull/470)
* Remove methods related to envelope by [@aloctavodia](https://github.com/aloctavodia) in [#471](https://github.com/arviz-devs/arviz-stats/pull/471)
* Use np.unique for superchain counts in rhat_nested by [@sheikhayaan](https://github.com/sheikhayaan) in [#474](https://github.com/arviz-devs/arviz-stats/pull/474)
* Fix R2 summaries with point_estimate="mode" by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#476](https://github.com/arviz-devs/arviz-stats/pull/476)
* Fix histogram on constant data by [@anishmehta24](https://github.com/anishmehta24) in [#475](https://github.com/arviz-devs/arviz-stats/pull/475)
* Change randomization strategy for pit values by [@aloctavodia](https://github.com/aloctavodia) in [#477](https://github.com/arviz-devs/arviz-stats/pull/477)
* Implement warnings for high pareto-k in power scaling by [@n-kall](https://github.com/n-kall) in [#452](https://github.com/arviz-devs/arviz-stats/pull/452)
* Improve diagnose message when divergences are detected by [@aloctavodia](https://github.com/aloctavodia) in [#479](https://github.com/arviz-devs/arviz-stats/pull/479)
* Accept bandwidth method names in any case in get_bw by [@anishmehta24](https://github.com/anishmehta24) in [#481](https://github.com/arviz-devs/arviz-stats/pull/481)
* Fix survival probabilities in generate_survival_curves by [@anishmehta24](https://github.com/anishmehta24) in [#480](https://github.com/arviz-devs/arviz-stats/pull/480)
* Relax minimum draws for `rhat_nested` by [@tjburch](https://github.com/tjburch) in [#442](https://github.com/arviz-devs/arviz-stats/pull/442)
* Fix PIT helpers with a single sample dimension by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#486](https://github.com/arviz-devs/arviz-stats/pull/486)
* Add axis argument and DataArray interface to r2 functions by [@sheikhayaan](https://github.com/sheikhayaan) in [#485](https://github.com/arviz-devs/arviz-stats/pull/485)
* Keep input shape in thin when chain_axis is None by [@anishmehta24](https://github.com/anishmehta24) in [#482](https://github.com/arviz-devs/arviz-stats/pull/482)
* Support multidimensional observations in metrics and loo_metrics by [@anishmehta24](https://github.com/anishmehta24) in [#483](https://github.com/arviz-devs/arviz-stats/pull/483)
* Return NaN from hdi when the input has NaN and skipna is False by [@kojikojikojikoji](https://github.com/kojikojikojikoji) in [#489](https://github.com/arviz-devs/arviz-stats/pull/489)
* Improve floating-point accuracy in moment matching and subsampling by [@yogadityag](https://github.com/yogadityag) in [#488](https://github.com/arviz-devs/arviz-stats/pull/488)
* Fix circular KDE with odd grid lengths by [@mottopanikeiku](https://github.com/mottopanikeiku) in [#504](https://github.com/arviz-devs/arviz-stats/pull/504)
* Raise ValueError for factor "auto" and groups other than "posterior" and "unconstrained_posterior" in thin by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#491](https://github.com/arviz-devs/arviz-stats/pull/491)
* Reduce MAD over sample_dims in summary median kinds by [@cristianchiriac](https://github.com/cristianchiriac) in [#496](https://github.com/arviz-devs/arviz-stats/pull/496)
* Fix bfmi with non-default chain_axis and draw_axis by [@anishmehta24](https://github.com/anishmehta24) in [#494](https://github.com/arviz-devs/arviz-stats/pull/494)
* Orient the kde2d kernel like the density grid by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#513](https://github.com/arviz-devs/arviz-stats/pull/513)
* Fix compute_ranks on constant integer data and over several axes by [@anishmehta24](https://github.com/anishmehta24) in [#495](https://github.com/arviz-devs/arviz-stats/pull/495)
* Use pointwise_diff in base _diff_srs_estimator by [@yogadityag](https://github.com/yogadityag) in [#511](https://github.com/arviz-devs/arviz-stats/pull/511)
* Fix autocov and autocorr with axis=0 by [@anishmehta24](https://github.com/anishmehta24) in [#493](https://github.com/arviz-devs/arviz-stats/pull/493)
* Add loo_influence to the array layer by [@raashish1601](https://github.com/raashish1601) in [#478](https://github.com/arviz-devs/arviz-stats/pull/478)
* Use `to_dataarray` instead of deprecated `to_array` by [@jordandeklerk](https://github.com/jordandeklerk) in [#519](https://github.com/arviz-devs/arviz-stats/pull/519)
* Drop the **kwargs entry from histogram's docstring by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#506](https://github.com/arviz-devs/arviz-stats/pull/506)
* Support boolean variables in summary and quantile-based statistics by [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) in [#522](https://github.com/arviz-devs/arviz-stats/pull/522)
* Display current values in a SummaryDataFrame after they change by [@cristianchiriac](https://github.com/cristianchiriac) in [#499](https://github.com/arviz-devs/arviz-stats/pull/499)
* Improve summary tests by [@aloctavodia](https://github.com/aloctavodia) in [#523](https://github.com/arviz-devs/arviz-stats/pull/523)
* Keep the two largest integers in separate histogram bins by [@G26karthik](https://github.com/G26karthik) in [#505](https://github.com/arviz-devs/arviz-stats/pull/505)
* Fit the right tail of the mixture weights for loo(mixture=True) pareto_k by [@Viranshul-P](https://github.com/Viranshul-P) in [#515](https://github.com/arviz-devs/arviz-stats/pull/515)
* Fit pareto_khat on the weights when log_weights=True by [@Viranshul-P](https://github.com/Viranshul-P) in [#516](https://github.com/arviz-devs/arviz-stats/pull/516)
* Replace deprecated DataTree.ds with .dataset by [@jordandeklerk](https://github.com/jordandeklerk) in [#526](https://github.com/arviz-devs/arviz-stats/pull/526)
* Stabilize stacking weights against overflow in exp of pointwise ELPD by [@syahra712](https://github.com/syahra712) in [#501](https://github.com/arviz-devs/arviz-stats/pull/501)
* Use unbiased variance for kfold and lfo ELPD standard error by [@SahilKumar75](https://github.com/SahilKumar75) in [#530](https://github.com/arviz-devs/arviz-stats/pull/530)
* Fix ddof calculations by [@jordandeklerk](https://github.com/jordandeklerk) in [#531](https://github.com/arviz-devs/arviz-stats/pull/531)
* Flatten pointwise ELPD before differencing by [@jordandeklerk](https://github.com/jordandeklerk) in [#532](https://github.com/arviz-devs/arviz-stats/pull/532)
* Require pseudo-BMA when comparing subsampled LOO results by [@jordandeklerk](https://github.com/jordandeklerk) in [#533](https://github.com/arviz-devs/arviz-stats/pull/533)
* Select `update_subsample` observations by position by [@jordandeklerk](https://github.com/jordandeklerk) in [#543](https://github.com/arviz-devs/arviz-stats/pull/543)
* Rerun PSIS on new observations in `update_subsample` by [@jordandeklerk](https://github.com/jordandeklerk) in [#544](https://github.com/arviz-devs/arviz-stats/pull/544)
* Fit the left Pareto tail correctly for unsigned integer draws by [@syahra712](https://github.com/syahra712) in [#538](https://github.com/arviz-devs/arviz-stats/pull/538)
* Fix loo(mixture=True) when sample dims are not the leading dims by [@JoeyTan21](https://github.com/JoeyTan21) in [#545](https://github.com/arviz-devs/arviz-stats/pull/545)
* Bin boolean and unsigned integer data as integers in histogram by [@G26karthik](https://github.com/G26karthik) in [#528](https://github.com/arviz-devs/arviz-stats/pull/528)
* Fix smoothing for kl divergence by [@aloctavodia](https://github.com/aloctavodia) in [#561](https://github.com/arviz-devs/arviz-stats/pull/561)
* Drop `tox-gh-actions` from the test CI by [@jordandeklerk](https://github.com/jordandeklerk) in [#562](https://github.com/arviz-devs/arviz-stats/pull/562)
* Clip LOO-PIT values at 1 by [@jordandeklerk](https://github.com/jordandeklerk) in [#567](https://github.com/arviz-devs/arviz-stats/pull/567)
* Scale moment matching variances regardless of units by [@jordandeklerk](https://github.com/jordandeklerk) in [#568](https://github.com/arviz-devs/arviz-stats/pull/568)
* Keep `log_jacobian` in `loo_moment_match` and `reloo` by [@jordandeklerk](https://github.com/jordandeklerk) in [#569](https://github.com/arviz-devs/arviz-stats/pull/569)
* Fix psense with a single sample dimension by [@JoeyTan21](https://github.com/JoeyTan21) in [#565](https://github.com/arviz-devs/arviz-stats/pull/565)
* Accept NumPy scalar bandwidths in KDE by [@syahra712](https://github.com/syahra712) in [#558](https://github.com/arviz-devs/arviz-stats/pull/558)
* Fix spurious Pareto k warnings with `thin` in `loo_subsample` by [@jordandeklerk](https://github.com/jordandeklerk) in [#573](https://github.com/arviz-devs/arviz-stats/pull/573)
* Use the naive difference in `compare` when subsamples only partly overlap by [@jordandeklerk](https://github.com/jordandeklerk) in [#574](https://github.com/arviz-devs/arviz-stats/pull/574)
* Fix `loo_moment_match` with JAX-backed `upars` by [@jordandeklerk](https://github.com/jordandeklerk) in [#581](https://github.com/arviz-devs/arviz-stats/pull/581)
* Fix loo with log_weights when chain_axis is None by [@JoeyTan21](https://github.com/JoeyTan21) in [#576](https://github.com/arviz-devs/arviz-stats/pull/576)
* Allow integer factor without explicit sample_dims in accessors  by [@sheikhayaan](https://github.com/sheikhayaan) in [#572](https://github.com/arviz-devs/arviz-stats/pull/572)
* Fix unit dependence in _ess constant-array check by [@kanishka2708](https://github.com/kanishka2708) in [#583](https://github.com/arviz-devs/arviz-stats/pull/583)
* Select `reloo` observations by position by [@jordandeklerk](https://github.com/jordandeklerk) in [#586](https://github.com/arviz-devs/arviz-stats/pull/586)
* Keep sample_dims order for GroupBy input by [@kojikojikojikoji](https://github.com/kojikojikojikoji) in [#518](https://github.com/arviz-devs/arviz-stats/pull/518)
* Use mid-p values in the prit_c uniformity test by [@WeiLiuu](https://github.com/WeiLiuu) in [#588](https://github.com/arviz-devs/arviz-stats/pull/588)
* Count unique values per draw over all observation dims in point_interval_unique by [@syahra712](https://github.com/syahra712) in [#551](https://github.com/arviz-devs/arviz-stats/pull/551)
* Refactor Geyer by [@aloctavodia](https://github.com/aloctavodia) in [#589](https://github.com/arviz-devs/arviz-stats/pull/589)
* Use the PSIS tail length for the `loo_expectations` k-hat by [@jordandeklerk](https://github.com/jordandeklerk) in [#590](https://github.com/arviz-devs/arviz-stats/pull/590)
* Fix dtype-dependent tie breaking in compute_ranks by [@dhrubchatterjee16-lang](https://github.com/dhrubchatterjee16-lang) in [#602](https://github.com/arviz-devs/arviz-stats/pull/602)
* Fix cancellation in _ps_tail and underflow in pgeneralized_pareto by [@yogadityag](https://github.com/yogadityag) in [#601](https://github.com/arviz-devs/arviz-stats/pull/601)
* speed up mtc_c by [@aloctavodia](https://github.com/aloctavodia) in [#592](https://github.com/arviz-devs/arviz-stats/pull/592)
* Use raw log_likelihood ratios for loo_expectations k-hat by [@vyassoham](https://github.com/vyassoham) in [#616](https://github.com/arviz-devs/arviz-stats/pull/616)
* Add circular support to rhat, ess, mcse and summary by [@jgraving](https://github.com/jgraving) in [#610](https://github.com/arviz-devs/arviz-stats/pull/610)
* Add loo_resample from arviz-plots by [@dhrubchatterjee16-lang](https://github.com/dhrubchatterjee16-lang) in [#608](https://github.com/arviz-devs/arviz-stats/pull/608)
* Allow log_lik_fun in SamplingWrapper.check_implemented_methods by [@vyassoham](https://github.com/vyassoham) in [#622](https://github.com/arviz-devs/arviz-stats/pull/622)
* Add `model` to `lfo_cv` for PyMC and Bambi models by [@jordandeklerk](https://github.com/jordandeklerk) in [#613](https://github.com/arviz-devs/arviz-stats/pull/613)
* Fix pylint CI error by [@jordandeklerk](https://github.com/jordandeklerk) in [#626](https://github.com/arviz-devs/arviz-stats/pull/626)
* Fix p_loo calculation in loo mixture by [@jordandeklerk](https://github.com/jordandeklerk) in [#623](https://github.com/arviz-devs/arviz-stats/pull/623)
* Handle scalar probs in loo_influence by [@vyassoham](https://github.com/vyassoham) in [#624](https://github.com/arviz-devs/arviz-stats/pull/624)
* Normalize log weights returned by loo(mixture=True) by [@jordandeklerk](https://github.com/jordandeklerk) in [#628](https://github.com/arviz-devs/arviz-stats/pull/628)
* Fix NaN subsampling dse for plain LOO models in compare by [@jordandeklerk](https://github.com/jordandeklerk) in [#630](https://github.com/arviz-devs/arviz-stats/pull/630)
* Fix numba backend quantile fallback and kde options by [@ahmedxali84](https://github.com/ahmedxali84) in [#629](https://github.com/arviz-devs/arviz-stats/pull/629)
* Fix bfmi with a single sample dimension by [@anishmehta24](https://github.com/anishmehta24) in [#591](https://github.com/arviz-devs/arviz-stats/pull/591)
* Compute the tail ESS at the ends of the `ci_prob` interval by [@kojikojikojikoji](https://github.com/kojikojikojikoji) in [#498](https://github.com/arviz-devs/arviz-stats/pull/498)
* Use per class counts for balanced accuracy standard error by [@SahilKumar75](https://github.com/SahilKumar75) in [#542](https://github.com/arviz-devs/arviz-stats/pull/542)
* Use sample_dims when extracting in weight_predictions by [@anishmehta24](https://github.com/anishmehta24) in [#548](https://github.com/arviz-devs/arviz-stats/pull/548)
* Handle stacked sample dim in ppc-pit and rootogram by [@aloctavodia](https://github.com/aloctavodia) in [#650](https://github.com/arviz-devs/arviz-stats/pull/650)
* Fix histogram reduction over all axes with axis=None by [@00FY](https://github.com/00FY) in [#549](https://github.com/arviz-devs/arviz-stats/pull/549)
* Accept NumPy scalars as bayes_factor reference values by [@syahra712](https://github.com/syahra712) in [#557](https://github.com/arviz-devs/arviz-stats/pull/557)
* Fix return type in `bayes_factor` docstring by [@sujalzombie01](https://github.com/sujalzombie01) in [#571](https://github.com/arviz-devs/arviz-stats/pull/571)
* Fix dct1d reordering for odd lengths ([#633](https://github.com/arviz-devs/arviz-stats/issues/633)) by [@msranjana](https://github.com/msranjana) in [#643](https://github.com/arviz-devs/arviz-stats/pull/643)
* Do not round coordinate columns in summary with fmt=long by [@junho0831](https://github.com/junho0831) in [#639](https://github.com/arviz-devs/arviz-stats/pull/639)
* Extend multimodal HDI intervals to the cell edges by [@thribhuvan003](https://github.com/thribhuvan003) in [#618](https://github.com/arviz-devs/arviz-stats/pull/618)
* Use whole-number bins for batched integer histograms by [@huzaifaakhtar7](https://github.com/huzaifaakhtar7) in [#646](https://github.com/arviz-devs/arviz-stats/pull/646)
* Truncation of Shapley values for POT and PRIT uniformity tests by [@florence-bockting](https://github.com/florence-bockting) in [#658](https://github.com/arviz-devs/arviz-stats/pull/658)
* Add `loo_resample` to array and DataArray layers by [@jordandeklerk](https://github.com/jordandeklerk) in [#644](https://github.com/arviz-devs/arviz-stats/pull/644)
* Fix subsetting and flagged observations in text pit checks by [@aloctavodia](https://github.com/aloctavodia) in [#659](https://github.com/arviz-devs/arviz-stats/pull/659)

### Documentation

* Add links to EABM chapters for warnings and diagnostic messages by [@saheli56](https://github.com/saheli56) in [#521](https://github.com/arviz-devs/arviz-stats/pull/521)
* Document how KDE options reach the array implementation by [@henrivalle](https://github.com/henrivalle) in [#584](https://github.com/arviz-devs/arviz-stats/pull/584)
* Add `AGENTS.md` with bug guidance by [@jordandeklerk](https://github.com/jordandeklerk) in [#605](https://github.com/arviz-devs/arviz-stats/pull/605)
* Update README to clarify that ArviZ is not participating in GSoC 2027 by [@aloctavodia](https://github.com/aloctavodia) in [#649](https://github.com/arviz-devs/arviz-stats/pull/649)
* Document bin edge shapes for per-chain and pooled histograms by [@00FY](https://github.com/00FY) in [#651](https://github.com/arviz-devs/arviz-stats/pull/651)
* Add link to main ArviZ documentation by [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) in [#638](https://github.com/arviz-devs/arviz-stats/pull/638)
* Document bins argument for HDI and raise error if unequal bins are used by [@aloctavodia](https://github.com/aloctavodia) in [#653](https://github.com/arviz-devs/arviz-stats/pull/653)
* Add templates by [@aloctavodia](https://github.com/aloctavodia) in [#662](https://github.com/arviz-devs/arviz-stats/pull/662)
* Update contributing guide by [@aloctavodia](https://github.com/aloctavodia) in [#665](https://github.com/arviz-devs/arviz-stats/pull/665)



## New Contributors
* [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) made their first contribution in [#469](https://github.com/arviz-devs/arviz-stats/pull/469)
* [@n-kall](https://github.com/n-kall) made their first contribution in [#452](https://github.com/arviz-devs/arviz-stats/pull/452)
* [@kojikojikojikoji](https://github.com/kojikojikojikoji) made their first contribution in [#489](https://github.com/arviz-devs/arviz-stats/pull/489)
* [@mottopanikeiku](https://github.com/mottopanikeiku) made their first contribution in [#504](https://github.com/arviz-devs/arviz-stats/pull/504)
* [@cristianchiriac](https://github.com/cristianchiriac) made their first contribution in [#496](https://github.com/arviz-devs/arviz-stats/pull/496)
* [@raashish1601](https://github.com/raashish1601) made their first contribution in [#478](https://github.com/arviz-devs/arviz-stats/pull/478)
* [@saheli56](https://github.com/saheli56) made their first contribution in [#521](https://github.com/arviz-devs/arviz-stats/pull/521)
* [@G26karthik](https://github.com/G26karthik) made their first contribution in [#505](https://github.com/arviz-devs/arviz-stats/pull/505)
* [@Viranshul-P](https://github.com/Viranshul-P) made their first contribution in [#515](https://github.com/arviz-devs/arviz-stats/pull/515)
* [@syahra712](https://github.com/syahra712) made their first contribution in [#501](https://github.com/arviz-devs/arviz-stats/pull/501)
* [@SahilKumar75](https://github.com/SahilKumar75) made their first contribution in [#530](https://github.com/arviz-devs/arviz-stats/pull/530)
* [@JoeyTan21](https://github.com/JoeyTan21) made their first contribution in [#545](https://github.com/arviz-devs/arviz-stats/pull/545)
* [@kanishka2708](https://github.com/kanishka2708) made their first contribution in [#583](https://github.com/arviz-devs/arviz-stats/pull/583)
* [@henrivalle](https://github.com/henrivalle) made their first contribution in [#584](https://github.com/arviz-devs/arviz-stats/pull/584)
* [@WeiLiuu](https://github.com/WeiLiuu) made their first contribution in [#588](https://github.com/arviz-devs/arviz-stats/pull/588)
* [@dhrubchatterjee16-lang](https://github.com/dhrubchatterjee16-lang) made their first contribution in [#602](https://github.com/arviz-devs/arviz-stats/pull/602)
* [@vyassoham](https://github.com/vyassoham) made their first contribution in [#616](https://github.com/arviz-devs/arviz-stats/pull/616)
* [@jgraving](https://github.com/jgraving) made their first contribution in [#610](https://github.com/arviz-devs/arviz-stats/pull/610)
* [@ahmedxali84](https://github.com/ahmedxali84) made their first contribution in [#629](https://github.com/arviz-devs/arviz-stats/pull/629)
* [@00FY](https://github.com/00FY) made their first contribution in [#549](https://github.com/arviz-devs/arviz-stats/pull/549)
* [@sujalzombie01](https://github.com/sujalzombie01) made their first contribution in [#571](https://github.com/arviz-devs/arviz-stats/pull/571)
* [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) made their first contribution in [#638](https://github.com/arviz-devs/arviz-stats/pull/638)
* [@msranjana](https://github.com/msranjana) made their first contribution in [#643](https://github.com/arviz-devs/arviz-stats/pull/643)
* [@junho0831](https://github.com/junho0831) made their first contribution in [#639](https://github.com/arviz-devs/arviz-stats/pull/639)
* [@thribhuvan003](https://github.com/thribhuvan003) made their first contribution in [#618](https://github.com/arviz-devs/arviz-stats/pull/618)
* [@huzaifaakhtar7](https://github.com/huzaifaakhtar7) made their first contribution in [#646](https://github.com/arviz-devs/arviz-stats/pull/646)
* [@florence-bockting](https://github.com/florence-bockting) made their first contribution in [#658](https://github.com/arviz-devs/arviz-stats/pull/658)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.3.3...v1.4.0

[Changes][v1.4.0]


<a id="v1.3.3"></a>
# [v1.3.3](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.3.3) - 2026-09-25

## What's Changed
* Add PSIS LFO-CV by [@TeemuSailynoja](https://github.com/TeemuSailynoja) in [#305](https://github.com/arviz-devs/arviz-stats/pull/305)
* Accept coords in ci_in_rope, as its docstring documents by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#443](https://github.com/arviz-devs/arviz-stats/pull/443)
* Correct interval for pit evaluation by [@aloctavodia](https://github.com/aloctavodia) in [#451](https://github.com/arviz-devs/arviz-stats/pull/451)
* Only build the summary's LaTeX repr when asked for by [@habakan](https://github.com/habakan) in [#448](https://github.com/arviz-devs/arviz-stats/pull/448)
* Add bivariate histogram and hexbin statistics by [@tjburch](https://github.com/tjburch) in [#438](https://github.com/arviz-devs/arviz-stats/pull/438)
* Add ELPD subclasses  by [@jordandeklerk](https://github.com/jordandeklerk) in [#449](https://github.com/arviz-devs/arviz-stats/pull/449)
* Add default `ci_kind` handling in `ci_in_rope` by [@jordandeklerk](https://github.com/jordandeklerk) in [#453](https://github.com/arviz-devs/arviz-stats/pull/453)
* Miscelaneous docstrings fixes by [@aloctavodia](https://github.com/aloctavodia) in [#454](https://github.com/arviz-devs/arviz-stats/pull/454)
* Update citation information by [@aloctavodia](https://github.com/aloctavodia) in [#455](https://github.com/arviz-devs/arviz-stats/pull/455)
* More miscellaneous docstring fixes by [@aloctavodia](https://github.com/aloctavodia) in [#456](https://github.com/arviz-devs/arviz-stats/pull/456)
* Fix ddof in `summary` std computation by [@jordandeklerk](https://github.com/jordandeklerk) in [#458](https://github.com/arviz-devs/arviz-stats/pull/458)
* Hexbin and histogram2d: Use adaptive binning by [@aloctavodia](https://github.com/aloctavodia) in [#457](https://github.com/arviz-devs/arviz-stats/pull/457)
* Fix histogram with array-like bins by [@anishmehta24](https://github.com/anishmehta24) in [#459](https://github.com/arviz-devs/arviz-stats/pull/459)
* Allow hdi with prob=1 by [@anishmehta24](https://github.com/anishmehta24) in [#460](https://github.com/arviz-devs/arviz-stats/pull/460)


## New Contributors
* [@TeemuSailynoja](https://github.com/TeemuSailynoja) made their first contribution in [#305](https://github.com/arviz-devs/arviz-stats/pull/305)
* [@habakan](https://github.com/habakan) made their first contribution in [#448](https://github.com/arviz-devs/arviz-stats/pull/448)
* [@tjburch](https://github.com/tjburch) made their first contribution in [#438](https://github.com/arviz-devs/arviz-stats/pull/438)
* [@anishmehta24](https://github.com/anishmehta24) made their first contribution in [#459](https://github.com/arviz-devs/arviz-stats/pull/459)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.3.2...v1.3.3

[Changes][v1.3.3]


<a id="v1.3.2"></a>
# [v1.3.2](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.3.2) - 2026-09-05

## What's Changed

### Maintenance and bug fixes
* Respect ci_kind in summary for the stats and all kinds by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#416](https://github.com/arviz-devs/arviz-stats/pull/416)
* Remove deprecated inplace in sort_values by [@aloctavodia](https://github.com/aloctavodia) in [#417](https://github.com/arviz-devs/arviz-stats/pull/417)
* Write the bandwidth into the kde gufunc output by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#414](https://github.com/arviz-devs/arviz-stats/pull/414)
* Ensure correct order for bounds in circular std by [@aloctavodia](https://github.com/aloctavodia) in [#418](https://github.com/arviz-devs/arviz-stats/pull/418)
* Add PyMC and Bambi support for `loo_subsample` by [@jordandeklerk](https://github.com/jordandeklerk) in [#411](https://github.com/arviz-devs/arviz-stats/pull/411)
* Fix `p_loo` calculation in sub-sampled PSIS-LOO-CV by [@jordandeklerk](https://github.com/jordandeklerk) in [#421](https://github.com/arviz-devs/arviz-stats/pull/421)
* Fix rounding of `subsampling_dse` in `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#422](https://github.com/arviz-devs/arviz-stats/pull/422)
* Honour circular in the Numba KDE by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#423](https://github.com/arviz-devs/arviz-stats/pull/423)
* Fix _mcse_sd to use ESS of squared deviations by [@aloctavodia](https://github.com/aloctavodia) in [#429](https://github.com/arviz-devs/arviz-stats/pull/429)
* Fix custom limits for circular KDE by [@jordandeklerk](https://github.com/jordandeklerk) in [#430](https://github.com/arviz-devs/arviz-stats/pull/430)
* Fix Kaplan–Meier estimates for integer event times by [@jordandeklerk](https://github.com/jordandeklerk) in [#431](https://github.com/arviz-devs/arviz-stats/pull/431)
* Fix covariance and split steps in `loo_moment_match` by [@jordandeklerk](https://github.com/jordandeklerk) in [#432](https://github.com/arviz-devs/arviz-stats/pull/432)
* Fix `num_samples` default in survival curves by [@jordandeklerk](https://github.com/jordandeklerk) in [#433](https://github.com/arviz-devs/arviz-stats/pull/433)
* Fix bug in acc_balanced, and switch to ddof=1 by [@aloctavodia](https://github.com/aloctavodia) in [#434](https://github.com/arviz-devs/arviz-stats/pull/434)
* Fix `loo_subsample` pointwise output for multi-dim observations by [@jordandeklerk](https://github.com/jordandeklerk) in [#435](https://github.com/arviz-devs/arviz-stats/pull/435)
* Fix reloo SE, log weights, and input checks by [@jordandeklerk](https://github.com/jordandeklerk) in [#436](https://github.com/arviz-devs/arviz-stats/pull/436)
* Fix jacobian term for p_loo by [@aloctavodia](https://github.com/aloctavodia) in [#437](https://github.com/arviz-devs/arviz-stats/pull/437)

### Documentation
* Correct the BaseArray summary statistic docstrings by [@VenishPaneliya](https://github.com/VenishPaneliya) in [#427](https://github.com/arviz-devs/arviz-stats/pull/427)
* Add weight_predictions to docs, add example by [@aloctavodia](https://github.com/aloctavodia) in [#424](https://github.com/arviz-devs/arviz-stats/pull/424)

## New Contributors
* [@VenishPaneliya](https://github.com/VenishPaneliya) made their first contribution in [#416](https://github.com/arviz-devs/arviz-stats/pull/416)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.3.1...v1.3.2

[Changes][v1.3.2]


<a id="v1.3.1"></a>
# [v1.3.1](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.3.1) - 2026-08-21

## What's Changed
* Fix NaN in `loo_score` CRPS and simplify score calculations by [@jordandeklerk](https://github.com/jordandeklerk) in [#405](https://github.com/arviz-devs/arviz-stats/pull/405)
* Fix truncated Cauchy combination: restore correct denominator ([#409](https://github.com/arviz-devs/arviz-stats/issues/409)) by [@jarotter](https://github.com/jarotter) in [#410](https://github.com/arviz-devs/arviz-stats/pull/410)

## New Contributors
* [@jarotter](https://github.com/jarotter) made their first contribution in [#410](https://github.com/arviz-devs/arviz-stats/pull/410)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.3.0...v1.3.1

[Changes][v1.3.1]


<a id="v1.3.0"></a>
# [v1.3.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.3.0) - 2026-08-11

## What's Changed

### New Features
* Summary: Preserve raw data and auto behaviour by [@aloctavodia](https://github.com/aloctavodia) in [#379](https://github.com/arviz-devs/arviz-stats/pull/379)
* Enhance k-fold cross-validation with random seed and pointwise handling by [@jordandeklerk](https://github.com/jordandeklerk) in [#382](https://github.com/arviz-devs/arviz-stats/pull/382)
* Add moment matching arg to main `loo()` function by [@jordandeklerk](https://github.com/jordandeklerk) in [#386](https://github.com/arviz-devs/arviz-stats/pull/386)

### Documentation
* Update Code of Conduct by [@OriolAbril](https://github.com/OriolAbril) in [#369](https://github.com/arviz-devs/arviz-stats/pull/369)
* Fix typos, grammar, and deprecated links in README and diagnostics by [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) in [#387](https://github.com/arviz-devs/arviz-stats/pull/387)

### Maintenance and bug fixes
* Update expected values in test_metrics_acc by [@sethaxen](https://github.com/sethaxen) in [#377](https://github.com/arviz-devs/arviz-stats/pull/377)
* Standardize loo_influence for std/var by dividing by the statistic itself ([#337](https://github.com/arviz-devs/arviz-stats/issues/337)) by [@laishettikarthik-tech](https://github.com/laishettikarthik-tech) in [#371](https://github.com/arviz-devs/arviz-stats/pull/371)
* Refactor `loo_kfold` to fix group assignment by [@jordandeklerk](https://github.com/jordandeklerk) in [#375](https://github.com/arviz-devs/arviz-stats/pull/375)
* Add multi-chain uniformity test by [@aloctavodia](https://github.com/aloctavodia) in [#378](https://github.com/arviz-devs/arviz-stats/pull/378)
* Replace absolufy-imports with ruff TID and rename ruff hook to ruff-check by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#376](https://github.com/arviz-devs/arviz-stats/pull/376)
* Better handling of custom folds and multi-dim likelihoods in `loo_kfold()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#380](https://github.com/arviz-devs/arviz-stats/pull/380)
* Add helper functions for moment matching with PyMC and Bambi by [@aloctavodia](https://github.com/aloctavodia) in [#373](https://github.com/arviz-devs/arviz-stats/pull/373)
* heterogeneous computation fixes by [@OriolAbril](https://github.com/OriolAbril) in [#366](https://github.com/arviz-devs/arviz-stats/pull/366)
* Rename LOO helper function files for consistency  by [@jordandeklerk](https://github.com/jordandeklerk) in [#385](https://github.com/arviz-devs/arviz-stats/pull/385)
* Fix `bayesian_r2` silently using Bernoulli pseudo-variance when scale is omitted. by [@CamSalda](https://github.com/CamSalda) in [#389](https://github.com/arviz-devs/arviz-stats/pull/389)
* Make pred_mean and scale required in bayesian_r2 by [@CamSalda](https://github.com/CamSalda) in [#391](https://github.com/arviz-devs/arviz-stats/pull/391)
* Fix upcoming deprecation in scipy.sparse by [@OriolAbril](https://github.com/OriolAbril) in [#394](https://github.com/arviz-devs/arviz-stats/pull/394)
* Fix reloo k threshold by [@sheikhayaan](https://github.com/sheikhayaan) in [#399](https://github.com/arviz-devs/arviz-stats/pull/399)
* Convert ary to mutable numpy array in _ps_tail to support JAX arrays by [@TheSkyentist](https://github.com/TheSkyentist) in [#368](https://github.com/arviz-devs/arviz-stats/pull/368)
* Use ESS azstats method in moment matching by [@jordandeklerk](https://github.com/jordandeklerk) in [#401](https://github.com/arviz-devs/arviz-stats/pull/401)
* Add helpful error message when hdi_prob is passed instead of prob by [@sheikhayaan](https://github.com/sheikhayaan) in [#392](https://github.com/arviz-devs/arviz-stats/pull/392)


## New Contributors
* [@laishettikarthik-tech](https://github.com/laishettikarthik-tech) made their first contribution in [#371](https://github.com/arviz-devs/arviz-stats/pull/371)
* [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) made their first contribution in [#387](https://github.com/arviz-devs/arviz-stats/pull/387)
* [@CamSalda](https://github.com/CamSalda) made their first contribution in [#389](https://github.com/arviz-devs/arviz-stats/pull/389)
* [@sheikhayaan](https://github.com/sheikhayaan) made their first contribution in [#399](https://github.com/arviz-devs/arviz-stats/pull/399)
* [@TheSkyentist](https://github.com/TheSkyentist) made their first contribution in [#368](https://github.com/arviz-devs/arviz-stats/pull/368)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.2.0...v1.3.0

[Changes][v1.3.0]


<a id="v1.2.0"></a>
# [v1.2.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.2.0) - 2026-06-12

## What's Changed
* Return shapley values in original order by [@aloctavodia](https://github.com/aloctavodia) in [#358](https://github.com/arviz-devs/arviz-stats/pull/358)
* scale ISJ bw estimate by grid range rather than data range by [@zachjweiner](https://github.com/zachjweiner) in [#360](https://github.com/arviz-devs/arviz-stats/pull/360)
* Add kde2d functions by [@aloctavodia](https://github.com/aloctavodia) in [#362](https://github.com/arviz-devs/arviz-stats/pull/362)
* Generalize and refactor bayes_factor by [@aloctavodia](https://github.com/aloctavodia) in [#361](https://github.com/arviz-devs/arviz-stats/pull/361)
* Add p_worse, diff and elpd diagnostics to compare by [@aloctavodia](https://github.com/aloctavodia) in [#363](https://github.com/arviz-devs/arviz-stats/pull/363)
* prepare release by [@OriolAbril](https://github.com/OriolAbril) in [#364](https://github.com/arviz-devs/arviz-stats/pull/364)

## New Contributors
* [@zachjweiner](https://github.com/zachjweiner) made their first contribution in [#360](https://github.com/arviz-devs/arviz-stats/pull/360)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.1.0...v1.2.0

[Changes][v1.2.0]


<a id="v1.1.0"></a>
# [v1.1.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.1.0) - 2026-04-23

## What's Changed

### New features
* Generalize loo expectations by [@aloctavodia](https://github.com/aloctavodia) in [#312](https://github.com/arviz-devs/arviz-stats/pull/312)
* Add std, var, iqr and mad by [@aloctavodia](https://github.com/aloctavodia) in [#306](https://github.com/arviz-devs/arviz-stats/pull/306)
* Set histogram density=True by default by [@aatifjunaid](https://github.com/aatifjunaid) in [#307](https://github.com/arviz-devs/arviz-stats/pull/307)
* Add method to compute influential observations based on leave-one-out expectations by [@aloctavodia](https://github.com/aloctavodia) in [#321](https://github.com/arviz-devs/arviz-stats/pull/321)
* Add custom log-likelihood to `loo()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#322](https://github.com/arviz-devs/arviz-stats/pull/322)
* Add new uniformity test by [@aloctavodia](https://github.com/aloctavodia) in [#316](https://github.com/arviz-devs/arviz-stats/pull/316)
* Fix mcse for circular variables by [@aloctavodia](https://github.com/aloctavodia) in [#341](https://github.com/arviz-devs/arviz-stats/pull/341)
* Make elpd_diff negative by [@aloctavodia](https://github.com/aloctavodia) in [#342](https://github.com/arviz-devs/arviz-stats/pull/342)


### Maintenance and bug fixes
* Improve error handling and messages in BaseArray by [@ShivamRajSri](https://github.com/ShivamRajSri) in [#281](https://github.com/arviz-devs/arviz-stats/pull/281)
* Silence edge-case runtime warnings in dispersion helpers by [@sjiang83](https://github.com/sjiang83) in [#319](https://github.com/arviz-devs/arviz-stats/pull/319)
* ci: treat warnings as errors in arviz-stats test configuration by [@sjiang83](https://github.com/sjiang83) in [#315](https://github.com/arviz-devs/arviz-stats/pull/315)
* Update rootogram helpers by [@OriolAbril](https://github.com/OriolAbril) in [#330](https://github.com/arviz-devs/arviz-stats/pull/330)
* Preserve observed_data coordinates in weight_predictions by [@ShivamRajSri](https://github.com/ShivamRajSri) in [#285](https://github.com/arviz-devs/arviz-stats/pull/285)
* Pre-commit: update ruff hook from v0.6.9 to v0.15.6 by [@mahidhiman12](https://github.com/mahidhiman12) in [#334](https://github.com/arviz-devs/arviz-stats/pull/334)
* Update pit helpers to support sample_dims by [@OriolAbril](https://github.com/OriolAbril) in [#335](https://github.com/arviz-devs/arviz-stats/pull/335)
* Add ignore for xarray related timedelta dtype deprecation by [@OriolAbril](https://github.com/OriolAbril) in [#347](https://github.com/arviz-devs/arviz-stats/pull/347)
* Fix Numba array backend edge cases and maximize pure Python test coverage by [@player3zxcvbnm](https://github.com/player3zxcvbnm) in [#320](https://github.com/arviz-devs/arviz-stats/pull/320)
* Clean uniform test implementation by [@aloctavodia](https://github.com/aloctavodia) in [#352](https://github.com/arviz-devs/arviz-stats/pull/352)
* Add pareto_pit by [@aloctavodia](https://github.com/aloctavodia) in [#353](https://github.com/arviz-devs/arviz-stats/pull/353)

### Documentation
* Remove long docstring examples by [@jordandeklerk](https://github.com/jordandeklerk) in [#326](https://github.com/arviz-devs/arviz-stats/pull/326)
* Remove `khat` display in example docstring by [@jordandeklerk](https://github.com/jordandeklerk) in [#336](https://github.com/arviz-devs/arviz-stats/pull/336)
* Fix compare() docstring, return object column name now matches docstring by [@Cab14bacc](https://github.com/Cab14bacc) in [#340](https://github.com/arviz-devs/arviz-stats/pull/340)
* Update `compare()` docstring by [@jordandeklerk](https://github.com/jordandeklerk) in [#346](https://github.com/arviz-devs/arviz-stats/pull/346)
* Enhance method descriptions for R-hat computation by [@Gaurav-Borse-dev](https://github.com/Gaurav-Borse-dev) in [#343](https://github.com/arviz-devs/arviz-stats/pull/343)
* Document kwargs for kde across all layers by [@player3zxcvbnm](https://github.com/player3zxcvbnm) in [#327](https://github.com/arviz-devs/arviz-stats/pull/327)


## New Contributors
* [@ShivamRajSri](https://github.com/ShivamRajSri) made their first contribution in [#281](https://github.com/arviz-devs/arviz-stats/pull/281)
* [@aatifjunaid](https://github.com/aatifjunaid) made their first contribution in [#307](https://github.com/arviz-devs/arviz-stats/pull/307)
* [@sjiang83](https://github.com/sjiang83) made their first contribution in [#319](https://github.com/arviz-devs/arviz-stats/pull/319)
* [@mahidhiman12](https://github.com/mahidhiman12) made their first contribution in [#334](https://github.com/arviz-devs/arviz-stats/pull/334)
* [@Cab14bacc](https://github.com/Cab14bacc) made their first contribution in [#340](https://github.com/arviz-devs/arviz-stats/pull/340)
* [@player3zxcvbnm](https://github.com/player3zxcvbnm) made their first contribution in [#320](https://github.com/arviz-devs/arviz-stats/pull/320)
* [@Gaurav-Borse-dev](https://github.com/Gaurav-Borse-dev) made their first contribution in [#343](https://github.com/arviz-devs/arviz-stats/pull/343)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v1.0.0...v1.1.0

[Changes][v1.1.0]


<a id="v1.0.0"></a>
# [v1.0.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.0.0) - 2026-03-02

## What's Changed

### New features
* ecdf_pit: ensure the envelope starts at 0 and ends at 1 by [@aloctavodia](https://github.com/aloctavodia) in [#288](https://github.com/arviz-devs/arviz-stats/pull/288)
* Add ability to specify a reference model in `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#291](https://github.com/arviz-devs/arviz-stats/pull/291)
* Add functions for `loo_subsample` to array layer by [@jordandeklerk](https://github.com/jordandeklerk) in [#287](https://github.com/arviz-devs/arviz-stats/pull/287)
* Use custom rounding rules for summary by [@aloctavodia](https://github.com/aloctavodia) in [#294](https://github.com/arviz-devs/arviz-stats/pull/294)
* Add custom rounding rules to compare by [@aloctavodia](https://github.com/aloctavodia) in [#304](https://github.com/arviz-devs/arviz-stats/pull/304)
* Add diagnose by [@aloctavodia](https://github.com/aloctavodia) in [#299](https://github.com/arviz-devs/arviz-stats/pull/299)

### Maintenance and bug fixes
* Fix CI after arviz-base and h5netcdf updates by [@tomicapretto](https://github.com/tomicapretto) in [#286](https://github.com/arviz-devs/arviz-stats/pull/286)
* Fix bins computation by [@aloctavodia](https://github.com/aloctavodia) in [#295](https://github.com/arviz-devs/arviz-stats/pull/295)
* Fix bug compute_pit_for_histogram by [@aloctavodia](https://github.com/aloctavodia) in [#308](https://github.com/arviz-devs/arviz-stats/pull/308)
* update dependencies by [@OriolAbril](https://github.com/OriolAbril) in [#309](https://github.com/arviz-devs/arviz-stats/pull/309)

### Documentation
* Add missing entry for mean and median by [@aloctavodia](https://github.com/aloctavodia) in [#292](https://github.com/arviz-devs/arviz-stats/pull/292)
* Improvements to contributing docs and workflow by [@OriolAbril](https://github.com/OriolAbril) in [#296](https://github.com/arviz-devs/arviz-stats/pull/296)


**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v0.8.0...v1.0.0

[Changes][v1.0.0]


<a id="v0.8.0"></a>
# [v0.8.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v0.8.0) - 2026-01-15

## What's Changed

### New features

* Add original Pareto k to `ELPDData` for moment matching by [@jordandeklerk](https://github.com/jordandeklerk) in [#246](https://github.com/arviz-devs/arviz-stats/pull/246)
* Track full importance weights and compute `n_eff_i` in moment matching by [@jordandeklerk](https://github.com/jordandeklerk) in [#248](https://github.com/arviz-devs/arviz-stats/pull/248)
* Add group argument to residual_r2 and bayesian_r2 by [@aloctavodia](https://github.com/aloctavodia) in [#254](https://github.com/arviz-devs/arviz-stats/pull/254)
* Add mean and median functions, use consistent rounding by [@aloctavodia](https://github.com/aloctavodia) in [#255](https://github.com/arviz-devs/arviz-stats/pull/255)
* Add `calculate_khat_bin_edges` for Pareto k diagnostics by [@jordandeklerk](https://github.com/jordandeklerk) in [#257](https://github.com/arviz-devs/arviz-stats/pull/257)
* Expose moment matched log-weights by [@jordandeklerk](https://github.com/jordandeklerk) in [#253](https://github.com/arviz-devs/arviz-stats/pull/253)
* Change internal Pareto stacking dimension name by [@jordandeklerk](https://github.com/jordandeklerk) in [#259](https://github.com/arviz-devs/arviz-stats/pull/259)
* Add array-only interface for `loo()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#251](https://github.com/arviz-devs/arviz-stats/pull/251)
* Add mixture importance sampling LOO-CV support by [@jordandeklerk](https://github.com/jordandeklerk) in [#260](https://github.com/arviz-devs/arviz-stats/pull/260)
* Add function to weight predictions by [@aloctavodia](https://github.com/aloctavodia) in [#263](https://github.com/arviz-devs/arviz-stats/pull/263)
* Add bfmi by [@aloctavodia](https://github.com/aloctavodia) in [#270](https://github.com/arviz-devs/arviz-stats/pull/270)
* Add top_only argument and match density by [@aloctavodia](https://github.com/aloctavodia) in [#272](https://github.com/arviz-devs/arviz-stats/pull/272)
* Add function to compute density diagnostics by [@aloctavodia](https://github.com/aloctavodia) in [#273](https://github.com/arviz-devs/arviz-stats/pull/273)
* Add fmt argument to summary by [@aloctavodia](https://github.com/aloctavodia) in [#280](https://github.com/arviz-devs/arviz-stats/pull/280)

### Maintenance and bug fixes

* Fix `r2_score` and add more R2 flavors by [@aloctavodia](https://github.com/aloctavodia) in [#242](https://github.com/arviz-devs/arviz-stats/pull/242)
* Use faster cdf for hypergeometric by [@aloctavodia](https://github.com/aloctavodia) in [#256](https://github.com/arviz-devs/arviz-stats/pull/256)
* Fix bug, remove bootstrapping, and handle residuals for ppc_pava by [@aloctavodia](https://github.com/aloctavodia) in [#261](https://github.com/arviz-devs/arviz-stats/pull/261)
* Fix histogram and ecdf for multiple models by [@aloctavodia](https://github.com/aloctavodia) in [#264](https://github.com/arviz-devs/arviz-stats/pull/264)
* Fix qds for plotting by [@aloctavodia](https://github.com/aloctavodia) in [#266](https://github.com/arviz-devs/arviz-stats/pull/266)
* Add numba to docs tox environment by [@jordandeklerk](https://github.com/jordandeklerk) in [#268](https://github.com/arviz-devs/arviz-stats/pull/268)
* Centralize PSIS-LOO-CV computations in `array` layer by [@jordandeklerk](https://github.com/jordandeklerk) in [#267](https://github.com/arviz-devs/arviz-stats/pull/267)
* Fix finite-sample bias in PSIS-LOO CRPS/SCRPS by [@jordandeklerk](https://github.com/jordandeklerk) in [#271](https://github.com/arviz-devs/arviz-stats/pull/271)
* Fix and simplify computation for rootogram data also adds option for median and mode by [@aloctavodia](https://github.com/aloctavodia) in [#274](https://github.com/arviz-devs/arviz-stats/pull/274)
* Use processed dts in difference_ecdf_pit by [@aloctavodia](https://github.com/aloctavodia) in [#276](https://github.com/arviz-devs/arviz-stats/pull/276)
* Bump the actions group with 2 updates by [@dependabot](https://github.com/dependabot)[bot] in [#277](https://github.com/arviz-devs/arviz-stats/pull/277)
* Move more LOO functions into the `array` layer by [@jordandeklerk](https://github.com/jordandeklerk) in [#275](https://github.com/arviz-devs/arviz-stats/pull/275)
* Return non finite values unmodified by [@aloctavodia](https://github.com/aloctavodia) in [#278](https://github.com/arviz-devs/arviz-stats/pull/278)

### Documentation

* Add version attribute and api crosref by [@OriolAbril](https://github.com/OriolAbril) in [#245](https://github.com/arviz-devs/arviz-stats/pull/245)
* Correct some minor grammar issues by [@star1327p](https://github.com/star1327p) in [#247](https://github.com/arviz-devs/arviz-stats/pull/247)
* Add link to moment matching EABM chapter by [@jordandeklerk](https://github.com/jordandeklerk) in [#252](https://github.com/arviz-devs/arviz-stats/pull/252)
* Add link to EABM for posterior corrections by [@jordandeklerk](https://github.com/jordandeklerk) in [#265](https://github.com/arviz-devs/arviz-stats/pull/265)

## New Contributors

* [@tomicapretto](https://github.com/tomicapretto) made their first contribution in [#282](https://github.com/arviz-devs/arviz-stats/pull/282)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v0.7.0...v0.8.0

[Changes][v0.8.0]


<a id="v0.7.0"></a>
# [v0.7.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v0.7.0) - 2025-11-11

## What's Changed

### New features
* Add reloo for exact refitting in PSIS-LOO-CV by [@jordandeklerk](https://github.com/jordandeklerk) in [#148](https://github.com/arviz-devs/arviz-stats/pull/148)
* Add method for multiple chains, remove optimization method by [@aloctavodia](https://github.com/aloctavodia) in [#151](https://github.com/arviz-devs/arviz-stats/pull/151)
* Log Weights API change for LOO functions by [@jordandeklerk](https://github.com/jordandeklerk) in [#156](https://github.com/arviz-devs/arviz-stats/pull/156)
* Add warnings for finite data and fix computation for discrete data by [@aloctavodia](https://github.com/aloctavodia) in [#159](https://github.com/arviz-devs/arviz-stats/pull/159)
* Add loo_kfold for exact K-fold cross validation  by [@jordandeklerk](https://github.com/jordandeklerk) in [#158](https://github.com/arviz-devs/arviz-stats/pull/158)
* Compute isotonic regression for categorical and ordinal data by [@aloctavodia](https://github.com/aloctavodia) in [#167](https://github.com/arviz-devs/arviz-stats/pull/167)
* Organize computations for visualizations and make it easy to apply on groupbys by [@OriolAbril](https://github.com/OriolAbril) in [#162](https://github.com/arviz-devs/arviz-stats/pull/162)
* Add functionality to compute quantile dots by [@aloctavodia](https://github.com/aloctavodia) in [#171](https://github.com/arviz-devs/arviz-stats/pull/171)
* Add mode computation by [@aloctavodia](https://github.com/aloctavodia) in [#174](https://github.com/arviz-devs/arviz-stats/pull/174)
* Add support for Jacobian adjustment to elpd_loo values by [@jordandeklerk](https://github.com/jordandeklerk) in [#175](https://github.com/arviz-devs/arviz-stats/pull/175)
* Add more informative errors for model comparison in `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#184](https://github.com/arviz-devs/arviz-stats/pull/184)
* Add `loo_i` function for single observation PSIS-LOO-CV computation by [@jordandeklerk](https://github.com/jordandeklerk) in [#182](https://github.com/arviz-devs/arviz-stats/pull/182)
* Add correct output for `loo_kfold()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#190](https://github.com/arviz-devs/arviz-stats/pull/190)
* Implement array interface ecdf by [@aloctavodia](https://github.com/aloctavodia) in [#188](https://github.com/arviz-devs/arviz-stats/pull/188)
* Add function `loo_score()` for CRPS and SCRPS using PWM identity  by [@jordandeklerk](https://github.com/jordandeklerk) in [#196](https://github.com/arviz-devs/arviz-stats/pull/196)
* Update default ci_prob value by [@aloctavodia](https://github.com/aloctavodia) in [#200](https://github.com/arviz-devs/arviz-stats/pull/200)
* Add functions to support plot_ppc_censored by [@aloctavodia](https://github.com/aloctavodia) in [#203](https://github.com/arviz-devs/arviz-stats/pull/203)
* Add subsampling support in `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#216](https://github.com/arviz-devs/arviz-stats/pull/216)
* Add order statistic diagnostic for `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#237](https://github.com/arviz-devs/arviz-stats/pull/237)



### Maintenance and bug fixes
* Remove extra metrics.py file by [@OriolAbril](https://github.com/OriolAbril) in [#152](https://github.com/arviz-devs/arviz-stats/pull/152)
* Fix function-specific k-hat computation  by [@jordandeklerk](https://github.com/jordandeklerk) in [#165](https://github.com/arviz-devs/arviz-stats/pull/165)
* Fix loo_moment_match to be more modular by [@jordandeklerk](https://github.com/jordandeklerk) in [#166](https://github.com/arviz-devs/arviz-stats/pull/166)
* Bump actions/download-artifact from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#173](https://github.com/arviz-devs/arviz-stats/pull/173)
* Bump actions/checkout from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#172](https://github.com/arviz-devs/arviz-stats/pull/172)
* Bump actions/setup-python from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#194](https://github.com/arviz-devs/arviz-stats/pull/194)
* Fix typing issue in `compare()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#198](https://github.com/arviz-devs/arviz-stats/pull/198)
* Rework PLPD and LPD approximation for `loo_subsample()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#192](https://github.com/arviz-devs/arviz-stats/pull/192)
* Make hypergeom computation more robust by [@aloctavodia](https://github.com/aloctavodia) in [#199](https://github.com/arviz-devs/arviz-stats/pull/199)
* Add callable log likelihood argument to `loo_i()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#201](https://github.com/arviz-devs/arviz-stats/pull/201)
* Robustify pareto_min_ss computation by [@aloctavodia](https://github.com/aloctavodia) in [#204](https://github.com/arviz-devs/arviz-stats/pull/204)
* Survival helper: use view instead of copy by [@aloctavodia](https://github.com/aloctavodia) in [#205](https://github.com/arviz-devs/arviz-stats/pull/205)
* Make pareto_khat consistent with pareto_min_ss by [@aloctavodia](https://github.com/aloctavodia) in [#206](https://github.com/arviz-devs/arviz-stats/pull/206)
* Remove unused function by [@aloctavodia](https://github.com/aloctavodia) in [#207](https://github.com/arviz-devs/arviz-stats/pull/207)
* Add Python 3.13 to tests by [@aloctavodia](https://github.com/aloctavodia) in [#209](https://github.com/arviz-devs/arviz-stats/pull/209)
* Pin numba version by [@aloctavodia](https://github.com/aloctavodia) in [#210](https://github.com/arviz-devs/arviz-stats/pull/210)
* Use a lookup table for hypergeometric computation instead of numba by [@aloctavodia](https://github.com/aloctavodia) in [#211](https://github.com/arviz-devs/arviz-stats/pull/211)
* Fix the sign of PSIS inputs in `loo_approximate_posterior()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#213](https://github.com/arviz-devs/arviz-stats/pull/213)
* Add computational fixes for `loo_moment_match()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#212](https://github.com/arviz-devs/arviz-stats/pull/212)
* Make thin works with arrays by [@aloctavodia](https://github.com/aloctavodia) in [#214](https://github.com/arviz-devs/arviz-stats/pull/214)
* Automatically compute reff for pareto_khat by [@aloctavodia](https://github.com/aloctavodia) in [#215](https://github.com/arviz-devs/arviz-stats/pull/215)
* Patch computations in `compare()` for subsampling by [@jordandeklerk](https://github.com/jordandeklerk) in [#217](https://github.com/arviz-devs/arviz-stats/pull/217)
* Fix stacking weights computation by [@aloctavodia](https://github.com/aloctavodia) in [#226](https://github.com/arviz-devs/arviz-stats/pull/226)
* Add support for Jacobian adjustment to subsampled PSIS-LOO-CV by [@jordandeklerk](https://github.com/jordandeklerk) in [#227](https://github.com/arviz-devs/arviz-stats/pull/227)
* Bump actions/download-artifact from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#228](https://github.com/arviz-devs/arviz-stats/pull/228)
* Refactor and expand tests by [@jordandeklerk](https://github.com/jordandeklerk) in [#220](https://github.com/arviz-devs/arviz-stats/pull/220)
* Add Jacobian tests for PSIS-LOO-CV subsampling by [@jordandeklerk](https://github.com/jordandeklerk) in [#231](https://github.com/arviz-devs/arviz-stats/pull/231)
* Extend CI jobs and tox settings by [@OriolAbril](https://github.com/OriolAbril) in [#230](https://github.com/arviz-devs/arviz-stats/pull/230)
* Remove redundancy in `_split_moment_match()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#235](https://github.com/arviz-devs/arviz-stats/pull/235)


### Documentation
* Improve documentation  by [@jordandeklerk](https://github.com/jordandeklerk) in [#197](https://github.com/arviz-devs/arviz-stats/pull/197)
* Improve the API formatting for `arviz_stats.compare` by [@star1327p](https://github.com/star1327p) in [#202](https://github.com/arviz-devs/arviz-stats/pull/202)
* Remove tutorial section (and duplicated link) by [@aloctavodia](https://github.com/aloctavodia) in [#208](https://github.com/arviz-devs/arviz-stats/pull/208)
* Update the "See Also" parts of API Reference by [@star1327p](https://github.com/star1327p) in [#221](https://github.com/arviz-devs/arviz-stats/pull/221)
* Add links to Testing arviz-stats page by [@star1327p](https://github.com/star1327p) in [#222](https://github.com/arviz-devs/arviz-stats/pull/222)
* Add link to EABM chapter by [@jordandeklerk](https://github.com/jordandeklerk) in [#229](https://github.com/arviz-devs/arviz-stats/pull/229)
* Fix return docstrings for loo functions by [@jordandeklerk](https://github.com/jordandeklerk) in [#233](https://github.com/arviz-devs/arviz-stats/pull/233)
* Remove extra references in `arviz_stats.rhat` by [@star1327p](https://github.com/star1327p) in [#236](https://github.com/arviz-devs/arviz-stats/pull/236)
* Fix references and bullet points in `arviz_stats.rhat_nested` by [@star1327p](https://github.com/star1327p) in [#239](https://github.com/arviz-devs/arviz-stats/pull/239)
* Add the reference Säilynoja et al. (2022) from EABM by [@star1327p](https://github.com/star1327p) in [#241](https://github.com/arviz-devs/arviz-stats/pull/241)
* Change truncation_factor name to avoid possible confusion by [@aloctavodia](https://github.com/aloctavodia) in [#240](https://github.com/arviz-devs/arviz-stats/pull/240)
* Add tests for numpy logsumexp by [@jordandeklerk](https://github.com/jordandeklerk) in [#238](https://github.com/arviz-devs/arviz-stats/pull/238)



## New Contributors
* [@star1327p](https://github.com/star1327p) made their first contribution in [#202](https://github.com/arviz-devs/arviz-stats/pull/202)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v0.6.0...v0.7.0

[Changes][v0.7.0]


<a id="v0.6.0"></a>
# [v0.6.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v0.6.0) - 2025-06-16

## What's Changed

## New Features
* Add loo_pit function by [@aloctavodia](https://github.com/aloctavodia) in [#84](https://github.com/arviz-devs/arviz-stats/pull/84)
* Add randomized loo_pit by [@aloctavodia](https://github.com/aloctavodia) in [#85](https://github.com/arviz-devs/arviz-stats/pull/85)
* Add Nested rhat by [@aloctavodia](https://github.com/aloctavodia) in [#87](https://github.com/arviz-devs/arviz-stats/pull/87)
* Add loo expectations and metrics by [@aloctavodia](https://github.com/aloctavodia) in [#89](https://github.com/arviz-devs/arviz-stats/pull/89)
* Isotonic: add group option by [@aloctavodia](https://github.com/aloctavodia) in [#92](https://github.com/arviz-devs/arviz-stats/pull/92)
* Add group argument to difference_ecdf_pit by [@aloctavodia](https://github.com/aloctavodia) in [#94](https://github.com/arviz-devs/arviz-stats/pull/94)
* Update KDE computation & Bayes factor implementation ([#55](https://github.com/arviz-devs/arviz-stats/issues/55)) by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#95](https://github.com/arviz-devs/arviz-stats/pull/95)
* Adding rank normalisation methods to rhat_nested by [@zaxtax](https://github.com/zaxtax) in [#102](https://github.com/arviz-devs/arviz-stats/pull/102)
* Add loo_approximate_posterior function by [@jordandeklerk](https://github.com/jordandeklerk) in [#101](https://github.com/arviz-devs/arviz-stats/pull/101)
* Add loo_subsample function for large datasets by [@jordandeklerk](https://github.com/jordandeklerk) in [#106](https://github.com/arviz-devs/arviz-stats/pull/106)
* Add support for different variable names in loo_pit by [@jordandeklerk](https://github.com/jordandeklerk) in [#115](https://github.com/arviz-devs/arviz-stats/pull/115)
* Add R2 by [@aloctavodia](https://github.com/aloctavodia) in [#108](https://github.com/arviz-devs/arviz-stats/pull/108)
* Add Wasserstein distance and KL-divergence by [@aloctavodia](https://github.com/aloctavodia) in [#119](https://github.com/arviz-devs/arviz-stats/pull/119)
* Add "regular" metrics by [@aloctavodia](https://github.com/aloctavodia) in [#121](https://github.com/arviz-devs/arviz-stats/pull/121)
* Fix loo pit randomization by [@aloctavodia](https://github.com/aloctavodia) in [#120](https://github.com/arviz-devs/arviz-stats/pull/120)
* Add ci_in_rope by [@aloctavodia](https://github.com/aloctavodia) in [#123](https://github.com/arviz-devs/arviz-stats/pull/123)
* Add loo_moment_match by [@jordandeklerk](https://github.com/jordandeklerk) in [#126](https://github.com/arviz-devs/arviz-stats/pull/126)
* Add function-specific Pareto k-hat for loo_expectations by [@jordandeklerk](https://github.com/jordandeklerk) in [#132](https://github.com/arviz-devs/arviz-stats/pull/132)



## Maintenance and bug fixes
* Add more tests and examples for loo_metrics by [@aloctavodia](https://github.com/aloctavodia) in [#90](https://github.com/arviz-devs/arviz-stats/pull/90)
* Fix specific test failure by [@amaloney](https://github.com/amaloney) in [#99](https://github.com/arviz-devs/arviz-stats/pull/99)
* Autocorr, do not add coords by [@aloctavodia](https://github.com/aloctavodia) in [#97](https://github.com/arviz-devs/arviz-stats/pull/97)
* Start ess ess-related improvements by [@OriolAbril](https://github.com/OriolAbril) in [#44](https://github.com/arviz-devs/arviz-stats/pull/44)
* Testing infrastructure and architecture documentation by [@OriolAbril](https://github.com/OriolAbril) in [#103](https://github.com/arviz-devs/arviz-stats/pull/103)
* Fix ess prob validation by [@OriolAbril](https://github.com/OriolAbril) in [#109](https://github.com/arviz-devs/arviz-stats/pull/109)
* Fix ess prob validation by [@OriolAbril](https://github.com/OriolAbril) in [#110](https://github.com/arviz-devs/arviz-stats/pull/110)
* Fix HDF error in doc build by [@OriolAbril](https://github.com/OriolAbril) in [#113](https://github.com/arviz-devs/arviz-stats/pull/113)
* Improve publish workflow by [@OriolAbril](https://github.com/OriolAbril) in [#117](https://github.com/arviz-devs/arviz-stats/pull/117)
* Improved bayes_factor for multi-variable support by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#104](https://github.com/arviz-devs/arviz-stats/pull/104)
* Fix summary bugs and add tests by [@aloctavodia](https://github.com/aloctavodia) in [#128](https://github.com/arviz-devs/arviz-stats/pull/128)
* psense: update link warning by [@aloctavodia](https://github.com/aloctavodia) in [#133](https://github.com/arviz-devs/arviz-stats/pull/133)
* enforce dim+sample_dims convention on functions by [@OriolAbril](https://github.com/OriolAbril) in [#131](https://github.com/arviz-devs/arviz-stats/pull/131)
* Remove "anes" dataset from tests by [@aloctavodia](https://github.com/aloctavodia) in [#135](https://github.com/arviz-devs/arviz-stats/pull/135)
* update tests to use arviz_base by [@aloctavodia](https://github.com/aloctavodia) in [#137](https://github.com/arviz-devs/arviz-stats/pull/137)
* Computational fixes for loo_moment_match by [@jordandeklerk](https://github.com/jordandeklerk) in [#141](https://github.com/arviz-devs/arviz-stats/pull/141)
* raise when extra kwargs present in hdi&kde, add test for eti,hdi,kde&histogram by [@OriolAbril](https://github.com/OriolAbril) in [#143](https://github.com/arviz-devs/arviz-stats/pull/143)

## Documentation
* Fix link eabm by [@aloctavodia](https://github.com/aloctavodia) in [#105](https://github.com/arviz-devs/arviz-stats/pull/105)
* Add overview guide by [@aloctavodia](https://github.com/aloctavodia) in [#129](https://github.com/arviz-devs/arviz-stats/pull/129)

## New Contributors
* [@rohanbabbar04](https://github.com/rohanbabbar04) made their first contribution in [#93](https://github.com/arviz-devs/arviz-stats/pull/93)
* [@amaloney](https://github.com/amaloney) made their first contribution in [#99](https://github.com/arviz-devs/arviz-stats/pull/99)
* [@zaxtax](https://github.com/zaxtax) made their first contribution in [#102](https://github.com/arviz-devs/arviz-stats/pull/102)
* [@jordandeklerk](https://github.com/jordandeklerk) made their first contribution in [#101](https://github.com/arviz-devs/arviz-stats/pull/101)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v0.5.0...v0.6.0

[Changes][v0.6.0]


<a id="v0.5.0"></a>
# [v0.5.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v0.5.0) - 2025-03-21

## What's Changed
* Add randomized PIT by [@aloctavodia](https://github.com/aloctavodia) in [#75](https://github.com/arviz-devs/arviz-stats/pull/75)
* Simplify rank_ecdf by [@aloctavodia](https://github.com/aloctavodia) in [#76](https://github.com/arviz-devs/arviz-stats/pull/76)
* Add loo by [@aloctavodia](https://github.com/aloctavodia) in [#77](https://github.com/arviz-devs/arviz-stats/pull/77)
* Add Compare by [@aloctavodia](https://github.com/aloctavodia) in [#78](https://github.com/arviz-devs/arviz-stats/pull/78)
* Cap tail at 20% by [@aloctavodia](https://github.com/aloctavodia) in [#79](https://github.com/arviz-devs/arviz-stats/pull/79)
* Transform PIT values into ETI coverage values by [@aloctavodia](https://github.com/aloctavodia) in [#80](https://github.com/arviz-devs/arviz-stats/pull/80)


## New Contributors
* [@github-actions](https://github.com/github-actions) made their first contribution in [#73](https://github.com/arviz-devs/arviz-stats/pull/73)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v.0.4.0...v0.5.0

[Changes][v0.5.0]


<a id="v.0.4.0"></a>
# [v.0.4.0](https://github.com/arviz-devs/arviz-stats/releases/tag/v.0.4.0) - 2025-03-05

## What's Changed
* move in power_scale_dataset from arviz-plots by [@aloctavodia](https://github.com/aloctavodia) in [#38](https://github.com/arviz-devs/arviz-stats/pull/38)
* Use datatree from xarray by [@OriolAbril](https://github.com/OriolAbril) in [#35](https://github.com/arviz-devs/arviz-stats/pull/35)
* Update pyproject.toml by [@OriolAbril](https://github.com/OriolAbril) in [#42](https://github.com/arviz-devs/arviz-stats/pull/42)
* Add functions by [@aloctavodia](https://github.com/aloctavodia) in [#39](https://github.com/arviz-devs/arviz-stats/pull/39)
* Add Rhat and MCSE functions by [@aloctavodia](https://github.com/aloctavodia) in [#47](https://github.com/arviz-devs/arviz-stats/pull/47)
* fix docstring mcse by [@aloctavodia](https://github.com/aloctavodia) in [#49](https://github.com/arviz-devs/arviz-stats/pull/49)
* Add thin function by [@aloctavodia](https://github.com/aloctavodia) in [#48](https://github.com/arviz-devs/arviz-stats/pull/48)
* Add separated prior and likelihood groups by [@aloctavodia](https://github.com/aloctavodia) in [#53](https://github.com/arviz-devs/arviz-stats/pull/53)
* Priorsense functions: allow inferencedata as input by [@aloctavodia](https://github.com/aloctavodia) in [#54](https://github.com/arviz-devs/arviz-stats/pull/54)
* Add bayes_factor function by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#52](https://github.com/arviz-devs/arviz-stats/pull/52)
* Add summary function by [@aloctavodia](https://github.com/aloctavodia) in [#51](https://github.com/arviz-devs/arviz-stats/pull/51)
* Add isotonic regression fit by [@aloctavodia](https://github.com/aloctavodia) in [#58](https://github.com/arviz-devs/arviz-stats/pull/58)
* isotonic_ fit, work on datatrees by [@aloctavodia](https://github.com/aloctavodia) in [#60](https://github.com/arviz-devs/arviz-stats/pull/60)
* psense: Enhance citations and references to external information sources. by [@aloctavodia](https://github.com/aloctavodia) in [#57](https://github.com/arviz-devs/arviz-stats/pull/57)
* utils functions for rootogram by [@aloctavodia](https://github.com/aloctavodia) in [#61](https://github.com/arviz-devs/arviz-stats/pull/61)
* change var_names argument to data_pairs for isotonic fit by [@aloctavodia](https://github.com/aloctavodia) in [#64](https://github.com/arviz-devs/arviz-stats/pull/64)
* Add autocorr accessor to _BaseAccessor class by [@suhaani-agarwal](https://github.com/suhaani-agarwal) in [#65](https://github.com/arviz-devs/arviz-stats/pull/65)
* Ensure we preserve number of observations by [@aloctavodia](https://github.com/aloctavodia) in [#66](https://github.com/arviz-devs/arviz-stats/pull/66)
* Add upper bound sphinx by [@aloctavodia](https://github.com/aloctavodia) in [#67](https://github.com/arviz-devs/arviz-stats/pull/67)
* Add functions for ecdf_pit and simultaneuous confidence bands computations by [@aloctavodia](https://github.com/aloctavodia) in [#69](https://github.com/arviz-devs/arviz-stats/pull/69)
* Automatic changelog and bump version by [@aloctavodia](https://github.com/aloctavodia) in [#70](https://github.com/arviz-devs/arviz-stats/pull/70)
* update dependencies for release by [@aloctavodia](https://github.com/aloctavodia) in [#72](https://github.com/arviz-devs/arviz-stats/pull/72)

## New Contributors
* [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) made their first contribution in [#52](https://github.com/arviz-devs/arviz-stats/pull/52)
* [@suhaani-agarwal](https://github.com/suhaani-agarwal) made their first contribution in [#65](https://github.com/arviz-devs/arviz-stats/pull/65)

**Full Changelog**: https://github.com/arviz-devs/arviz-stats/compare/v0.3.0...v.0.4.0

[Changes][v.0.4.0]


[v1.4.0]: https://github.com/arviz-devs/arviz-stats/compare/v1.3.3...v1.4.0
[v1.3.3]: https://github.com/arviz-devs/arviz-stats/compare/v1.3.2...v1.3.3
[v1.3.2]: https://github.com/arviz-devs/arviz-stats/compare/v1.3.1...v1.3.2
[v1.3.1]: https://github.com/arviz-devs/arviz-stats/compare/v1.3.0...v1.3.1
[v1.3.0]: https://github.com/arviz-devs/arviz-stats/compare/v1.2.0...v1.3.0
[v1.2.0]: https://github.com/arviz-devs/arviz-stats/compare/v1.1.0...v1.2.0
[v1.1.0]: https://github.com/arviz-devs/arviz-stats/compare/v1.0.0...v1.1.0
[v1.0.0]: https://github.com/arviz-devs/arviz-stats/compare/v0.8.0...v1.0.0
[v0.8.0]: https://github.com/arviz-devs/arviz-stats/compare/v0.7.0...v0.8.0
[v0.7.0]: https://github.com/arviz-devs/arviz-stats/compare/v0.6.0...v0.7.0
[v0.6.0]: https://github.com/arviz-devs/arviz-stats/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/arviz-devs/arviz-stats/compare/v.0.4.0...v0.5.0
[v.0.4.0]: https://github.com/arviz-devs/arviz-stats/tree/v.0.4.0

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->
