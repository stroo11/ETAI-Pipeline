"""
Preprocessing -- week 3: from diagnosis to a deployable recipe; week 4: row-preserving cleaning, a locked test set, and a configurable imputer.

Raw data in, model-ready split out, in three kinds of step:

1. `clean_dataset` -- stateless rules driven by the EDA diagnosis in config.yaml (canonical categories, placeholder / domain-rule violations -> NaN, redundant columns dropped). Nothing here is learned from the data, and since week 4 it is row-preserving (same rows, same order), so it runs unchanged on training data and on data to predict.
2. `drop_duplicate_rows` -- a training-data-only decision (week 4): it removes rows, so it runs once on the labelled file, before the dev/test split, and never on data to predict.
2b. `add_engineered_features` (week 6) -- fixed formulas (a rate, a flag, an interaction, fixed bins) chosen in config.yaml. Nothing is learned, so it runs before the split, like the missingness flags; a feature that needed a statistic of the data would have to be a Pipeline step instead.
3. `build_preprocessor` -- everything that IS learned (imputed medians/neighbours, encoder statistics, scaler centre/spread) lives in a ColumnTransformer that is fit on the training rows of each split / CV fold only, then applied unchanged to validation, test and inference rows.

None of these functions require the target column, so the same code runs on unlabeled data at inference time.

`sensitive_attr` (race) is still kept out of the model's input features entirely -- it is returned in `extras` only to audit fairness afterwards. See src/evaluate.py:fairness_report.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)


# ---------------------------------------------------------------- 1. cleaning

def canonicalize_categories(df: pd.DataFrame, canonical_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    """Strip whitespace, map known spelling/casing variants to one label, and turn placeholder tokens into NaN.
    A value that is neither a known variant nor a placeholder is kept as-is, so a genuinely new category doesn't silently disappear."""
    out = df.copy()
    for col, mapping in canonical_maps.items():
        if col not in out.columns:
            continue
        missing = out[col].isna()
        cleaned = out[col].astype(str).str.strip()
        out[col] = cleaned.str.lower().map(mapping).fillna(cleaned)
        out.loc[missing | out[col].isin(placeholder_tokens), col] = np.nan
    return out


def placeholders_to_missing(df: pd.DataFrame, placeholder_tokens: set) -> pd.DataFrame:
    """
    Week 9: placeholder tokens ("?", "-", "N/A", ...) become NaN in EVERY text column, not only in the columns with a
    canonical map. Until week 8 only mapped columns were checked, which was enough for COMPAS but left Adult's "?"
    in workclass / occupation / native_country as a category of its own. The value is compared stripped; anything that
    isn't a placeholder is left exactly as it was.
    """
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        is_placeholder = out[col].notna() & out[col].astype(str).str.strip().isin(placeholder_tokens)
        out.loc[is_placeholder, col] = np.nan
    return out


def apply_domain_rules(df: pd.DataFrame, domain_rules: dict) -> pd.DataFrame:
    """Values outside the valid [min, max] range of a column become NaN, so they get imputed like any other missing value."""
    out = df.copy()
    for col, bounds in domain_rules.items():
        if col not in out.columns:
            continue
        low, high = bounds.get("min", -np.inf), bounds.get("max", np.inf)
        out.loc[out[col].notna() & ~out[col].between(low, high), col] = np.nan
    return out


def recover_juv_fel_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extra finding (not in the EDA notebook): juvenile_total is never missing and always equals juv_fel + juv_misd + juv_other, so a missing juv_fel_count can be recovered exactly instead of imputed.
    Must run BEFORE juvenile_total is dropped as redundant, and AFTER domain rules (juvenile_total is itself -1 in the rows where juv_fel_count is -1, so those stay NaN).
    """
    out = df.copy()
    needed = {"juv_fel_count", "juvenile_total", "juv_misd_count", "juv_other_count"}
    if not needed.issubset(out.columns):
        return out
    recovered = out["juvenile_total"] - out["juv_misd_count"] - out["juv_other_count"]
    fillable = out["juv_fel_count"].isna() & (recovered >= 0)
    out.loc[fillable, "juv_fel_count"] = recovered[fillable]
    return out


def fix_age_cat(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extra finding (not in the EDA notebook): a few rows have an age_cat that contradicts age (e.g. age 51 labelled "Less than 25").
    age_cat is a deterministic function of age -- the dataset's own convention is <25, 25-44, >=45 -- so wherever age is valid it is recomputed from age. Where age is missing, the original age_cat is kept.
    """
    out = df.copy()
    if not {"age", "age_cat"}.issubset(out.columns):
        return out
    age = out["age"]
    derived = pd.Series(
        np.select([age < 25, age < 45], ["Less than 25", "25 - 45"], "Greater than 45"),
        index=out.index,
    )
    out.loc[age.notna(), "age_cat"] = derived[age.notna()]
    return out


# Week 9: dataset-specific repairs are switched on by name in the config (cleaning.derived_fixes), so a new dataset
# never runs COMPAS's fixes by accident -- and a new dataset can register its own here.
_DERIVED_FIXES = {
    "recover_juv_fel_count": recover_juv_fel_count,
    "fix_age_cat": fix_age_cat,
}


def clean_dataset(df: pd.DataFrame, cleaning: dict) -> pd.DataFrame:
    """
    Apply the EDA diagnosis (config.yaml -> preprocessing.cleaning). Target-agnostic and fit-free, so it is safe on the full dataset and on label-free inference data.

    Row-preserving (week 4): every input row comes out, in the same order. Removing duplicates is a training-only decision and lives in `drop_duplicate_rows()` -- at prediction time every row needs a prediction.
    """
    out = df.copy()
    placeholder_tokens = set(cleaning.get("placeholder_tokens") or [])

    # numeric columns that loaded as text because of placeholder tokens like "-"
    for col in cleaning.get("numeric_as_text") or []:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    out = apply_domain_rules(out, cleaning.get("domain_rules") or {})
    out = canonicalize_categories(out, cleaning.get("canonical_maps") or {}, placeholder_tokens)
    out = placeholders_to_missing(out, placeholder_tokens)          # week 9: every text column, not only the mapped ones
    for name in cleaning.get("derived_fixes") or []:
        if name not in _DERIVED_FIXES:
            raise ValueError(f"Unknown cleaning.derived_fixes entry: {name}. Options: {list(_DERIVED_FIXES)}")
        out = _DERIVED_FIXES[name](out)

    # redundant columns (multicollinearity), dropped only after they've been used above
    out = out.drop(columns=[c for c in cleaning.get("redundant_columns") or [] if c in out.columns])

    return out


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY (week 4). Drops exact duplicate rows and repeated ids (keeping the first), so the same person can't be counted twice -- or land in both the development set and the locked test set. Must run BEFORE `split_dev_test()`.
    Never call this on data you're predicting for: every row there needs a prediction.
    """
    # exact duplicates and repeated ids point at the same 72 rows
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


# ------------------------------------------------- 1b. engineered features (week 6)

def _priors_bin(df):
    # fixed edges: 0 | 1 | 2-3 | 4-9 | 10+  ->  0..4 (NaN stays NaN)
    return pd.cut(df["priors_count"], bins=[-np.inf, 0, 1, 3, 9, np.inf], labels=False)


_ENGINEERED = {
    # course example: a rate -- 2 priors at 19 is a different history from 2 priors at 45
    "priors_per_adult_year": lambda df: df["priors_count"] / (df["age"] - 17).clip(lower=1),
    # any juvenile offence at all (70% of them reoffend vs 41%); the three counts are almost always 0
    "has_juvenile_record": lambda df: (df[["juv_fel_count", "juv_misd_count", "juv_other_count"]]
                                       .sum(axis=1, min_count=3) > 0).astype(float)
                                      .where(df[["juv_fel_count", "juv_misd_count", "juv_other_count"]].notna().all(axis=1)),
    # interaction: priors only among the under-25s (a linear model can't multiply two features itself)
    "young_x_priors": lambda df: (df["age"] < 25).astype(float).where(df["age"].notna()) * df["priors_count"],
    # priors in fixed bins: a step function of priors, which a linear model can't build itself
    "priors_bin": _priors_bin,
}


def add_engineered_features(df: pd.DataFrame, names: list) -> pd.DataFrame:
    """
    Week 6 (challenge 1): adds the listed engineered columns (config.yaml -> preprocessing.engineered_features).
    Fixed formulas only -- nothing is learned from the data -- so this is safe before the split and on data to predict.
    A missing input gives a missing feature, which is then imputed inside the Pipeline like any other gap.
    """
    unknown = [n for n in names if n not in _ENGINEERED]
    if unknown:
        raise ValueError(f"Unknown engineered feature(s): {unknown}. Options: {list(_ENGINEERED)}")
    out = df.copy()
    for name in names:
        out[name] = _ENGINEERED[name](out)
    return out


def numeric_columns(prep_config: dict) -> list:
    """The numeric block's columns: the configured numeric features plus any engineered ones."""
    return prep_config["numeric_features"] + list(prep_config.get("engineered_features") or [])


# ------------------------------------------------------- 2. features / target

def mnar_columns(imputation: dict) -> list:
    """Columns whose missingness is informative (MNAR) -- they get a `<col>_was_missing` flag."""
    return [col for col, plan in imputation.items() if plan.get("indicator")]


def add_missingness_indicators(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each MNAR column, BEFORE that column gets imputed."""
    out = df.copy()
    for col in columns:
        out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def split_features_target(df: pd.DataFrame, target: str, sensitive_attr: str, drop_columns: list, imputation: dict,
                          audit_columns: list = None):
    """
    Returns (X, y, extras). On label-free inference data `y` is None -- nothing downstream requires the target.
    `extras` holds the sensitive attribute and any `audit_columns` (week 9: from the config -- COMPAS's own score for
    COMPAS, nothing for Adult), kept for the fairness audit, never used as model inputs.
    """
    df = add_missingness_indicators(df, mnar_columns(imputation))
    y = df[target] if target in df.columns else None
    extras = df[[c for c in [sensitive_attr, *(audit_columns or [])] if c in df.columns]].copy()
    excluded = set([target, sensitive_attr] + drop_columns)
    X = df[[c for c in df.columns if c not in excluded]]
    return X, y, extras


def split_dev_test(X, y, extras, test_size: float, random_state: int, date_column: str = None, gap_days: int = 0):
    """
    Sets the final test set aside (week 4 -- replaces week 2/3's `split_train_test`). Stratified, with X, y and extras kept row-aligned.
      - development set: everything we may learn from and compare models on. Holdout / cross-validation (src/evaluate.py) split it again into train and validation rows.
      - locked test set: never used to fit, tune, compare or choose anything. Its size and seed live in config.yaml -> test_set and are not changed after week 4.
    """
    if date_column:
        # week 12: with dates, the locked test set is the FUTURE -- the last test_size share of the dates -- and the
        # development rows stop gap_days before it, so no development label looks into the test period.
        dates = pd.to_datetime(X[date_column])
        cutoff = dates.quantile(1 - test_size)
        dev = (dates < cutoff - pd.Timedelta(days=gap_days)).to_numpy()
        test = (dates >= cutoff).to_numpy()
        return X[dev], X[test], y[dev], y[test], extras[dev], extras[test]
    return train_test_split(X, y, extras, test_size=test_size, random_state=random_state, stratify=y)


# ------------------------------------------------------ 3. leak-safe transformer

_SCALERS = {
    "none": lambda: "passthrough",
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    # unseen categories fall back to the target mean; the internal cross-fitting keeps a row's own label out of its encoding
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
}

# Week 10: one entry per numeric_imputer, like _SCALERS and _ENCODERS; each gets imputer_settings and a seed.
# "iterative" is MICE with one completed dataset; "random_forest" is the missForest idea (each column predicted from
# the others by a random forest). All of them learn from the FEATURE columns only, never from the target, so they
# run unchanged inside cross-validation and on new data to predict.
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def log1p_columns(X: pd.DataFrame, columns: list) -> pd.DataFrame:
    """log(1 + x) on the listed columns only (week 4). Changes the SHAPE of a skewed count -- something a scaler never does. NaN stays NaN, so imputation still sees the gap."""
    out = X.copy()
    for col in columns:
        out[col] = np.log1p(out[col])
    return out


class QuantileClipper(TransformerMixin, BaseEstimator):
    """
    Week 11 (challenge): caps every column to the [lower, upper] quantiles learned on the TRAINING rows (default the
    1st and 99th percentile), so an extreme value is pulled back to a limit instead of being removed. Learned, so it
    lives inside the Pipeline. Gaps stay gaps (the imputer fills them afterwards).
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(values, self.lower, axis=0)
        self.high_ = np.nanquantile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Week 11: appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def build_numeric_pipeline(prep_config: dict) -> Pipeline:
    """
    Numeric block: [optional log1p] -> scale -> impute (week 10: always scale first).
    KNN and the model-based imputers compare columns, so the columns must be on one scale BEFORE they run (a raw age of
    18-96 would otherwise drown out every count). sklearn's scalers ignore NaN when fitting and keep it when
    transforming, which is what makes scale-then-impute possible. For median / mean with a min-max scaler the order
    changes nothing: the median of a scaled column is the scaled median.
    """
    strategy = prep_config.get("numeric_imputer", "median")
    if strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric imputer: {strategy}. Options: {list(_NUMERIC_IMPUTERS)}")
    scaler = _SCALERS[prep_config["scaler"]]()
    log_features = prep_config.get("log_features") or []

    steps = []
    if log_features:
        steps.append(("log1p", FunctionTransformer(log1p_columns, kw_args={"columns": log_features},
                                                   feature_names_out="one-to-one")))
    imputer = _NUMERIC_IMPUTERS[strategy](prep_config.get("imputer_settings") or {}, prep_config.get("random_state"))
    clip = prep_config.get("clip_quantiles")         # week 11: e.g. [0.01, 0.99]; null = no capping
    if clip:
        steps.append(("clip", QuantileClipper(lower=clip[0], upper=clip[1])))
    steps += [("scale", scaler), ("impute", imputer)]
    return Pipeline(steps)


def build_preprocessor(prep_config: dict) -> ColumnTransformer:
    """
    Leak-safe ColumnTransformer: every imputer / encoder / scaler inside it is fit on the training rows only when the surrounding Pipeline is fit -- the training part of each CV fold, never the validation part.
    Every encoder tolerates categories it has never seen, so a new value at inference time doesn't crash the pipeline.
    """
    encoder_name, scaler_name = prep_config["encoder"], prep_config["scaler"]
    if encoder_name not in _ENCODERS:
        raise ValueError(f"Unknown encoder: {encoder_name}. Options: {list(_ENCODERS)}")
    if scaler_name not in _SCALERS:
        raise ValueError(f"Unknown scaler: {scaler_name}. Options: {list(_SCALERS)}")

    numeric_pipeline = build_numeric_pipeline(prep_config)
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", _ENCODERS[encoder_name](prep_config.get("random_state"))),
    ])
    indicator_columns = [f"{c}_was_missing" for c in mnar_columns(prep_config["imputation"])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns(prep_config)),
        ("categorical", categorical_pipeline, prep_config["categorical_features"]),
        ("indicators", "passthrough", indicator_columns),
    ])
