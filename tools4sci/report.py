import pandas as pd
import re
import tidypolars4sci as tp
from .stats import sig_marks
import numpy as np
import polars as pl

__all__ = ['models2tab', 'summary', 'summary_tidy', 'summary_long']

def to_latex(tibble, *args, **kws):
    return tibble.to_latex(*args, **kws)

def models2tab(models,
               fit_stats=["N. Obs.",
                          "R2 (adj)",
                          "R2 (pseudo)",
                          "BIC",
                          "AIC",
                          "Std. Error"],
               show_se=True,
               show_ci=False,
               show_stars=True,
               digits=4,
               latex = False,
               kws_latex = None,
               kws_multinomial={},
               covar_labels = None,
               interaction_char = {":":" x "},
               sanitize = True,
               sanitize_option='partial',
               linebreak=True,
               models_kws=None
               ):
    """Create a formatted coefficient summary table for fitted models.

    Parameters
    ----------
    models : fitted model, list of fitted models, or dict
        Fitted models to include in the table. A single model is labeled
        ``Model 1``; a list or tuple is labeled ``Model 1``, ``Model 2``, and
        so on. When a dictionary is supplied, its keys are used as the
        table's column names.
    models_kws : dict, optional
        Model-specific display options. For pewate fits,
        ``{"pewate": {"show_bounds": False}}`` omits the bound columns.
    fit_stats : list of str, optional
        Summary statistics to append below the coefficient rows, in display
        order. Available values are ``"N. Obs."``, ``"R2 (adj)"``,
        ``"R2 (pseudo)"``, ``"BIC"``, ``"AIC"``, and ``"Std. Error"``.
    show_se : bool, default=True
        Whether to show standard errors in parentheses below coefficients.
    show_ci : bool, default=False
        Whether to show confidence intervals below coefficients. Takes
        precedence over ``show_se`` when both are True.
        For pewate bounds, the outer confidence interval of the identified
        set is shown below the bound when either ``show_ci`` or ``show_se``
        is True.
    show_stars : bool, default=True
        Whether to append significance stars to coefficient estimates.
    linebreak : bool, default=True
        Whether to display estimates and their standard errors or confidence
        intervals on separate rows. If False, display them together in a
        single cell.
    digits : int, default=4
        Number of decimal places used to display estimates and fit statistics.
    latex : bool, default=False
        Whether to return the table as LaTeX rather than a tibble.
    kws_latex : dict, optional
        Keyword arguments passed to the table's ``to_latex`` method. Supplying
        this argument also produces LaTeX output.
    kws_multinomial : dict, default={}
        Options for multinomial models. Set ``"y_labels"`` to outcome labels
        indexed by category number.
    covar_labels : dict, optional
        Regular-expression replacements for coefficient names.
    interaction_char : dict, default={":": " x "}
        Regular-expression replacements for interaction separators in
        coefficient names.
    sanitize : bool, default=True
        Whether to simplify categorical-variable names.
    sanitize_option : str, default="partial"
        If ``"full"``, remove categorical variable names and retain only their
        categories. If ``"partial"``, retain both variable names and categories.

    Returns
    -------
    tidypolars4sci.tibble or str
        The formatted summary table, or its LaTeX representation when
        ``latex`` or ``kws_latex`` is supplied.
        Each pewate ``ate`` fit contributes ``(P)`` and ``(B)`` columns,
        followed by its diagnostics and robustness statistics.
    """
    kws_latex = kws_latex or {}
    if models_kws is None:
        models_kws = {}
    if not isinstance(models_kws, dict):
        raise TypeError("models_kws must be a dictionary")
    pewate_kws = models_kws.get("pewate", {})
    if not isinstance(pewate_kws, dict):
        raise TypeError("models_kws['pewate'] must be a dictionary")
    unknown_pewate_kws = set(pewate_kws) - {"show_bounds"}
    if unknown_pewate_kws:
        raise TypeError(f"Unknown pewate model option(s): {sorted(unknown_pewate_kws)}")
    if "show_bounds" in pewate_kws and not isinstance(pewate_kws["show_bounds"], bool):
        raise TypeError("models_kws['pewate']['show_bounds'] must be a bool")

    # Each column records its model and whether it contains pewate bounds.
    final_columns = []
    # ordered_params will hold the union of parameter names (in order of first appearance)
    ordered_params = []

    if isinstance(models, (list, tuple)):
        models = {f"Model {i+1}":m for i, m in enumerate(models)}
    elif not isinstance(models, dict):
        models = {"Model 1": models}

    has_pewate = False
        
    for i, (model_name, m) in enumerate(models.items()):
        # model_name = getattr(m, "model_name", f"Model {i+1}")
        if __models2tab_is_pewate_ate__(m):
            has_pewate = True
            point, point_ci, bounds, bound_ci = __models2tab_extract_pewate__(m)
            final_columns.append((f"{model_name} (P)", point,
                                  point_ci if show_ci else None, m, "point"))
            if pewate_kws.get("show_bounds", True):
                final_columns.append((f"{model_name} (B)", bounds,
                                      bound_ci, m, "bound"))
            for param in point:
                if param not in ordered_params:
                    ordered_params.append(param)
            continue
        res = __models2tab_extract_model_results__(m)
        ci_res = __models2tab_extract_model_confidence_intervals__(m) if show_ci else None
        
        # Check if this model is multinomial (MNLogit)
        if hasattr(m, 'model') and m.model.__class__.__name__ == 'MNLogit':
            # For each outcome level, create a separate column.
            for outcome in m.params.columns:
                if kws_multinomial.get("y_labels", False):
                    try:
                        y_name = kws_multinomial['y_labels'][outcome+2]
                    except:
                        assert False, ("All categories of the outcome "+
                                       "for a multinomial model should "+
                                       "be provided on y_label of "+
                                       "kws_multinomial")
                else:
                    y_name = outcome+2
                col_name = f"{model_name} {y_name}"
                final_columns.append((col_name, res[outcome],
                                      ci_res[outcome] if ci_res is not None else None,
                                      m, "other"))
            # Update ordered_params using the parameter names (the rows of m.params)
            for param in m.params.index:
                if param not in ordered_params:
                    ordered_params.append(param)
        else:
            # Non-multinomial model: res is a dict mapping parameter name to (est, se, pvalue)
            col_name = model_name
            final_columns.append((col_name, res, ci_res, m, "other"))
            for param in res.keys():
                if param not in ordered_params:
                    ordered_params.append(param)
    
    # Group the pewate strata and population parameters under headers.
    pewate_labels = {}
    if has_pewate:
        ordered_params, pewate_labels = __models2tab_group_pewate_params__(ordered_params)

    # Build the coefficient table.
    coef_table = pd.DataFrame(index=ordered_params,
                              columns=[col[0] for col in final_columns])
    se_table = pd.DataFrame(index=ordered_params,
                            columns=[col[0] for col in final_columns])
    ci_table = pd.DataFrame(index=ordered_params,
                            columns=[col[0] for col in final_columns])
    
    for col_name, res, ci_res, m, kind in final_columns:
        for param in ordered_params:
            if param in res:
                if kind == "bound":
                    lower, upper = res[param]
                    coef_table.loc[param, col_name] = f"[{lower:.{digits}f}, {upper:.{digits}f}]"
                    ci_lower, ci_upper = ci_res[param]
                    detail = f"({ci_lower:.{digits}f}, {ci_upper:.{digits}f})"
                    se_table.loc[param, col_name] = detail
                    ci_table.loc[param, col_name] = detail
                else:
                    est, se, p_val = res[param]
                    stars = (sig_marks([p_val])[0]
                             if show_stars and kind != "point" else "")
                    coef_table.loc[param, col_name] = f"{est:.{digits}f}{stars}"
                    se_table.loc[param, col_name] = f"({se:.{digits}f})"
                    if ci_res is not None:
                        lower, upper = ci_res[param]
                        ci_table.loc[param, col_name] = f"({lower:.{digits}f}, {upper:.{digits}f})"
                if not linebreak:
                    if show_ci:
                        coef_table.loc[param, col_name] += f" {ci_table.loc[param, col_name]}"
                    elif show_se:
                        coef_table.loc[param, col_name] += f" {se_table.loc[param, col_name]}"
            else:
                coef_table.loc[param, col_name] = ""
                se_table.loc[param, col_name] = ""
                ci_table.loc[param, col_name] = ""
    if pewate_labels:
        coef_table = coef_table.rename(index=pewate_labels)
        se_table = se_table.rename(index=pewate_labels)
        ci_table = ci_table.rename(index=pewate_labels)
    if linebreak and show_ci:
        coef_table = __models2tab_combine_tables__(coef_table, ci_table)
    elif linebreak and show_se:
        coef_table = __models2tab_combine_tables__(coef_table, se_table)
    if linebreak and (show_ci or show_se):
        # Drop the empty second line under the pewate group headers.
        headers = coef_table.index.isin(PEWATE_PARAMETER_GROUPS)
        coef_table = coef_table[~(headers & coef_table.index.duplicated())]

    # Build the summary statistics for each column.
    stats_dict = {}
    for col_name, res, ci_res, m, kind in final_columns:
        # Observations (pewate sample sizes are in the Diagnostics block)
        n_obs = int(m.nobs) if kind == "other" and hasattr(m, "nobs") else ""
        
        # R2 (adjusted) or pseudo R2
        if hasattr(m, "rsquared_adj"):
            r2_adj = m.rsquared_adj
            r2_adj_str = f"{r2_adj:.{digits}f}"
        elif hasattr(m, "prsquared"):
            r2_adj = m.prsquared
            r2_adj_str = f"{r2_adj:.{digits}f}"
        else:
            r2_adj_str = ""
            
        # R2 (pseudo) via method pseudo_rsquared() if available.
        r2_pseudo_str = ""
        if callable(getattr(m, "pseudo_rsquared", None)):
            try:
                r2_pseudo = m.pseudo_rsquared()
                r2_pseudo_str = f"{r2_pseudo:.{digits}f}"
            except Exception:
                r2_pseudo_str = ""
                
        # BIC and AIC
        bic = f"{m.bic:.{digits}f}" if hasattr(m, "bic") else ""
        aic = f"{m.aic:.{digits}f}" if hasattr(m, "aic") else ""
        
        # Determine standard error type.
        if hasattr(m, "cov_type"):
            cov_type = m.cov_type
        else:
            cov_type = "nonrobust"
        if isinstance(cov_type, str):
            cov_type_lower = cov_type.lower()
        else:
            cov_type_lower = str(cov_type).lower()
        if cov_type_lower in ['nonrobust']:
            se_type = "classical"
        elif cov_type_lower.startswith('hc'):
            se_type = "robust"
        elif "cluster" in cov_type_lower:
            se_type = "clustered"
        else:
            se_type = cov_type
        se_type = "" if kind in ("point", "bound") else se_type.title()
        
        col_stats = {
            "N. Obs.": n_obs,
            "R2 (adj)": r2_adj_str,
            "R2 (pseudo)": r2_pseudo_str,
            "BIC": bic,
            "AIC": aic,
            "Std. Error": se_type
        }
        if kind == "bound":
            col_stats = {key: "" for key in col_stats}
        stats_dict[col_name] = col_stats
    
    stats_df = pd.DataFrame(stats_dict)
    # Reorder rows in the stats_df according to fit_stats and drop entirely empty rows.
    stats_df = stats_df.reindex(fit_stats)
    stats_df = stats_df.loc[~(stats_df == "").all(axis=1)]
    
    # Append the summary statistics and, for pewate, the diagnostic blocks.
    tab_parts = [coef_table, stats_df]
    if has_pewate:
        extra_rows = ["Diagnostics", "  N experimental (used)",
                      "  N pre-exposure (used)", "  Z cells x V cells",
                      "  Dropped share", "  Reliability R (pooled)",
                      "  Linearity test p", "Sensitivity",
                      "  Robustness k (tau_E0)",
                      "  Robustness k (delta_1)",
                      "  Robustness k (tau_E)",
                      "  Robustness k (delta)"]
        extra_stats = pd.DataFrame("", index=extra_rows,
                                   columns=coef_table.columns)
        for col_name, _, _, m, kind in final_columns:
            if kind == "point":
                extra_stats[col_name] = __models2tab_pewate_stats__(m, digits)
        tab_parts.append(extra_stats)
    tab = pd.concat(tab_parts)
    tab = tab.astype(str)
    tab = tab.reset_index(drop=False, names='Covars')
    tab['Covars'] = tab['Covars'].mask(tab['Covars'] == tab['Covars'].shift(), "")
    tab = tp.from_pandas(tab)

    if sanitize:
        tab = tab.mutate(Covars = tp.map(['Covars'], lambda covar:
                                         __models2tab_sanitize_string__(
                                             s=covar,
                                             option=sanitize_option
                                         )))
    if covar_labels is not None:
        tab = tab.replace({'Covars':covar_labels}, regex=True)
    if interaction_char:
        tab = tab.replace({'Covars':interaction_char}, regex=True)

    res = tab.rename({"Covars":''})
    if latex or kws_latex:
        tabl = __model2tab_to_latex__(res, kws_latex)
        res = tabl

    return res

def __model2tab_to_latex__(res, kws_latex):
    if not kws_latex.get("footnotes", False):
        kws_latex |= {"footnotes" : {'r':[sig_marks()]}}
    else:
        if not kws_latex["footnotes"].get("r", False):
            kws_latex["footnotes"] = {'r':[sig_marks()]}
        else:
            if isinstance(kws_latex["footnotes"]['r'], str):
                kws_latex["footnotes"]['r'] = [kws_latex["footnotes"]['r']]
            kws_latex["footnotes"]['r'] += [sig_marks()]
    tabl = res.to_latex(**kws_latex)
    return tabl


def __models2tab_is_pewate_ate__(m):
    return any(cls.__module__ in ("preate.estimate", "pewate.estimate") and cls.__name__ == "ate"
               for cls in type(m).__mro__)


def __models2tab_extract_pewate__(m):
    point, point_ci, bounds, bound_ci = {}, {}, {}, {}
    for row in m.estimates.to_polars().iter_rows(named=True):
        param = row["parameter"]
        point[param] = (row["estimate"], row["se"], np.nan)
        point_ci[param] = (row["low"], row["high"])
        if np.isfinite(row["bound_low"]) and np.isfinite(row["bound_high"]):
            bounds[param] = (row["bound_low"], row["bound_high"])
            bound_ci[param] = (row["bound_ci_low"], row["bound_ci_high"])
    return point, point_ci, bounds, bound_ci


PEWATE_STRATA_PARAMETERS = ['tau_E0', 'delta_1', 'Delta_10']
PEWATE_POPULATION_PARAMETERS = ['tau_E', 'delta', 'Delta']
PEWATE_PARAMETER_GROUPS = {"Strata parameters": PEWATE_STRATA_PARAMETERS,
                           "Population parameters": PEWATE_POPULATION_PARAMETERS}


def __models2tab_group_pewate_params__(params):
    # Move strata and population parameters (and their uncorrected
    # versions) below header rows; indent them in the displayed labels.
    grouped = {header: [p for p in params if p.removesuffix("_unc") in names]
               for header, names in PEWATE_PARAMETER_GROUPS.items()}
    in_group = {p for members in grouped.values() for p in members}
    ordered = [p for p in params if p not in in_group]
    labels = {}
    for header, members in grouped.items():
        if members:
            ordered += [header] + members
            labels |= {p: f"  {p}" for p in members}
    return ordered, labels


def __models2tab_pewate_stats__(m, digits):
    diagnostics = m.diagnostics
    robustness = {row["conclusion"]: row["k"] for row in
                  m.sensitivity.table.to_polars().iter_rows(named=True)}
    if m.sensitivity.population is not None:
        robustness.update({row["conclusion"]: row["k"] for row in
                           m.sensitivity.population.to_polars().iter_rows(named=True)})

    def number(value):
        return f"{value:.{digits}f}" if np.isfinite(value) else ""

    return [
        "",
        f"{m.n['exp']} ({m.nobs})",
        f"{m.n['pre']} ({m.nobs_pre})",
        f"{m.K} × {m.M}",
        f"{diagnostics['support']['dropped_share']:.1%}",
        number(diagnostics['leverage']['R_pool']),
        number(diagnostics['linearity']['p_global']),
        "",
        number(robustness['tau_E0']),
        number(robustness['delta_1']),
        number(robustness.get('tau_E', np.nan)),
        number(robustness.get('delta', np.nan)),
    ]

def __models2tab_extract_model_results__(m):
    # Check if this is a multinomial model.
    if hasattr(m, 'model') and m.model.__class__.__name__ == 'MNLogit':
        # In MNLogit, m.params is a DataFrame with index = parameter names
        # and columns = outcome levels (non-reference levels).
        results = {}
        for outcome in m.params.columns:
            results[outcome] = {}
            for param in m.params.index:
                results[outcome][param] = (m.params.loc[param, outcome],
                                             m.bse.loc[param, outcome],
                                             m.pvalues.loc[param, outcome])
        return results
    else:
        # For non-multinomial models:
        if isinstance(m.params, pd.DataFrame):
            # Sometimes models return a DataFrame even if not multinomial.
            # Here we “flatten” the DataFrame so that keys are like "var (label)".
            flat_params = m.params.stack()
            flat_se = m.bse.stack()
            flat_pvals = m.pvalues.stack()
            results = {}
            for (var, label) in flat_params.index:
                param_name = f"{var} ({label})"
                results[param_name] = (flat_params.loc[(var, label)],
                                         flat_se.loc[(var, label)],
                                         flat_pvals.loc[(var, label)])
            return results
        else:
            # Most common case (e.g. OLS, Logit): m.params is a Series.
            return {param: (m.params[param], m.bse[param], m.pvalues[param])
                    for param in m.params.index}

def __models2tab_extract_model_confidence_intervals__(m):
    intervals = np.asarray(m.conf_int())

    if hasattr(m, 'model') and m.model.__class__.__name__ == 'MNLogit':
        n_terms = len(m.params.index)
        n_outcomes = len(m.params.columns)
        intervals = intervals.reshape(n_outcomes, n_terms, 2)
        return {
            outcome: {
                param: tuple(intervals[j, i])
                for i, param in enumerate(m.params.index)
            }
            for j, outcome in enumerate(m.params.columns)
        }

    if isinstance(m.params, pd.DataFrame):
        params = [f"{var} ({label})" for var, label in m.params.stack().index]
    else:
        params = list(m.params.index)
    intervals = intervals.reshape(len(params), 2)
    return {param: tuple(interval) for param, interval in zip(params, intervals)}

def __models2tab_sanitize_string__(s, option):
    # If "[T." is not found, return the original string.
    if "[T." not in s:
        new_s = s
    # This regex finds any substring that starts with zero or more word characters
    # (e.g. "pid" or "ab"), followed immediately by "[T.", then captures everything
    # up to the closing bracket, and then optionally any trailing characters
    # that are not a colon or a word character.
    # The replacement is just the captured group.
    else:
        if option =='full':
            new_s = re.sub(r'\w*\[T\.([^]]+)\][^:\w]*', r'\1', s)
        elif option=='partial':
            new_s = re.sub(r'([^]]+)\[T\.([^]]+)\][^:\w]*', r'\1 (\2)', s)
    return new_s

def __models2tab_combine_tables__(tab1, tab2):
    tab1 = tab1.assign(__order_1__=range(tab1.shape[0]), __order_2__=1)
    tab2 = tab2.assign(__order_1__=range(tab2.shape[0]), __order_2__=2)
    tab1 = pd.concat([tab1, tab2])\
                   .sort_values(['__order_1__', '__order_2__'])\
                   .drop(['__order_1__', '__order_2__'], axis=1)
    return tab1

summary = models2tab

def summary_tidy(models, models_kws=None, **kwargs):
    """Return a formatted model table, with point and bound columns for pewate.

    Parameters
    ----------
    models : fitted model, list of fitted models, or dict
        Fitted models, with dictionary keys used as column names.
    models_kws : dict, optional
        Options for a model type. Set
        ``models_kws={'pewate': {'show_bounds': False}}`` to omit the
        pewate bound columns. Point estimates, diagnostics, and robustness
        statistics remain in the table.
    **kwargs
        Display options passed to :func:`models2tab`.

    Returns
    -------
    tidypolars4sci.tibble or str
        A formatted table. Use :func:`summary_long` for numeric,
        one-row-per-parameter results.
    """
    return models2tab(models, models_kws=models_kws, **kwargs)


def summary_long(models, alpha=0.05):
    """Extract unrounded, tidy results from statsmodels and pewate fits.

    Parameters
    ----------
    models : fitted model, list of fitted models, or dict
        A single result object, a collection numbered ``Model 1``, etc., or a
        mapping from model names to fitted results.
    alpha : float, default 0.05
        Significance level for the confidence intervals (0.05 gives 95% CIs).
        Statsmodels intervals and statistics use each fitted model's covariance
        estimator and inference distribution. Pewate intervals are taken from
        the fit, whose confidence level was set when it was estimated.

    Returns
    -------
    tidypolars4sci.tibble
        One row per coefficient per model and, for multivariate results, per
        outcome. Columns are ``model``, ``outcome``, ``term``, ``estimate``,
        ``std_error``, ``statistic`` (t or z), ``pvalue``, ``ci_low``,
        ``ci_high``, ``nobs``, ``bound_low``, ``bound_high``,
        ``bound_ci_low``, and ``bound_ci_high``. Outcome is null for
        single-equation models;
        MNLogit outcomes use the fitted model's non-reference category labels.
        Pewate fits use their parameter names as terms and include sharp bounds
        and the outer CI of the identified set where available. Their
        ``statistic`` and ``pvalue`` are null. Statsmodels bound columns are
        null. Confidence limits occupy separate numeric columns.
        Original coefficient names and input model order are preserved.

    Examples
    --------
    >>> summary_long(fitted_model)
    >>> summary_long({"OLS": ols_result, "Logit": logit_result}, alpha=0.01)
    """

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if isinstance(models, dict):
        named_models = models.items()
    elif isinstance(models, (list, tuple)):
        named_models = [(f"Model {i + 1}", m) for i, m in enumerate(models)]
    else:
        named_models = [("Model 1", models)]

    rows = []
    for model_name, m in named_models:
        if __models2tab_is_pewate_ate__(m):
            for result in m.estimates.to_polars().iter_rows(named=True):
                rows.append({
                    "model": str(model_name),
                    "outcome": None,
                    "term": str(result["parameter"]),
                    "estimate": float(result["estimate"]),
                    "std_error": float(result["se"]),
                    "statistic": None,
                    "pvalue": None,
                    "ci_low": float(result["low"]),
                    "ci_high": float(result["high"]),
                    "nobs": float(m.nobs),
                    **{key: (float(result[key]) if np.isfinite(result[key])
                             else None)
                       for key in ("bound_low", "bound_high",
                                   "bound_ci_low", "bound_ci_high")},
                })
            continue
        if not all(hasattr(m, attr) for attr in
                   ("params", "bse", "tvalues", "pvalues", "conf_int")):
            raise TypeError(f"{model_name!r} must be a fitted statsmodels or pewate result")
        params = np.asarray(m.params)
        if params.ndim not in (1, 2):
            raise ValueError("Model parameters must have one or two dimensions")
        n_terms = params.shape[0]
        n_outcomes = params.shape[1] if params.ndim == 2 else 1
        if isinstance(m.params, (pd.Series, pd.DataFrame)):
            terms = list(m.params.index)
        else:
            terms = list(getattr(m.model, "exog_names", []))
            if len(terms) != n_terms:
                terms = [f"x{i + 1}" for i in range(n_terms)]

        outcomes = [None]
        if params.ndim == 2:
            if m.model.__class__.__name__ == "MNLogit":
                category_names = getattr(m.model, "_ynames_map", {})
                outcomes = [str(category_names.get(i + 1, i + 1))
                            for i in range(n_outcomes)]
            elif isinstance(m.params, pd.DataFrame):
                outcomes = [str(value) for value in m.params.columns]
            else:
                outcomes = [str(i + 1) for i in range(n_outcomes)]

        # statsmodels orders multi-equation confidence intervals by outcome,
        # then term, for both its pandas and ndarray result representations.
        intervals = np.asarray(m.conf_int(alpha=alpha)).reshape(
            n_outcomes, n_terms, 2)
        estimates, errors, statistics, pvalues = [
            np.asarray(values).reshape(n_terms, n_outcomes)
            for values in (m.params, m.bse, m.tvalues, m.pvalues)
        ]
        for j, outcome in enumerate(outcomes):
            for i, term in enumerate(terms):
                rows.append({
                    "model": str(model_name),
                    "outcome": outcome,
                    "term": str(term),
                    "estimate": float(estimates[i, j]),
                    "std_error": float(errors[i, j]),
                    "statistic": float(statistics[i, j]),
                    "pvalue": float(pvalues[i, j]),
                    "ci_low": float(intervals[j, i, 0]),
                    "ci_high": float(intervals[j, i, 1]),
                    "nobs": float(m.nobs) if hasattr(m, "nobs") else None,
                })

    schema = {"model": pl.String, "outcome": pl.String, "term": pl.String,
              "estimate": pl.Float64, "std_error": pl.Float64,
              "statistic": pl.Float64, "pvalue": pl.Float64,
              "ci_low": pl.Float64, "ci_high": pl.Float64,
              "nobs": pl.Float64, "bound_low": pl.Float64,
              "bound_high": pl.Float64, "bound_ci_low": pl.Float64,
              "bound_ci_high": pl.Float64}
    return tp.from_polars(pl.DataFrame(rows, schema=schema))
