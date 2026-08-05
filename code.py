"""
IEEE EXCELLENCE: IoT DATASET REDUCTION BENCHMARK (MULTI-DATASET TOTAL SUITE)
----------------------------------------------------------------------------
✅ Multi-dataset (config list)
✅ 14+ Models (Linear, SVM, Trees, Boosting, Neighbors, Neural, Bayes)
✅ 25+ Reductions (Filter/Wrapper/Hybrid + Sampling if imblearn installed)
✅ Extraction reducers: PCA, LDA (supervised), KernelPCA, Isomap (auto-skipped on huge n)
✅ Validation: Repeated Stratified 5-Fold CV + Hold-out Test
✅ Stats: Friedman + Nemenyi (paired per-split CV scores) — robust to NaNs
✅ CD diagrams + Best-model reports + (optional) Feature frequency
✅ Robust file reporting: CSV/TEX/PNG/TXT/JSON per dataset
✅ Windows safe: Matplotlib backend forced to Agg (no Tkinter/thread crash)
✅ NEVER-STOP mode: fold errors -> NaN (error_score), NaN-safe aggregation, auto-skip infeasible reducers/models

IMPORTANT NOTE ABOUT MDS:
- sklearn.manifold.MDS does NOT support a valid out-of-sample transform() for CV pipelines.
- Including MDS as a "reduction" inside CV would be invalid or break.
- Therefore, MDS is provided only as an OPTIONAL visualization helper (post-hoc), not in benchmark reducers.
"""

# ------------------- Google Drive (Colab) -------------------
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# ------------------- Confirm imbalanced-learn -------------------
import sys
import importlib
importlib.invalidate_caches()

try:
    import imblearn
    from imblearn.over_sampling import SMOTE
    print("✅ imbalanced-learn is now ACTIVE and found!")
except ImportError:
    print("❌ Still not found. Adding local site-packages to path...")
    sys.path.append('/usr/local/lib/python3.12/dist-packages')
    import imblearn
    from imblearn.over_sampling import SMOTE
    print("✅ imbalanced-learn found after manual path adjustment!")

# --- IMPORTANT: must be BEFORE importing matplotlib.pyplot ---
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend avoids Tkinter main-thread crashes on Windows

import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import friedmanchisquare
import scikit_posthocs as sp

from joblib import parallel_backend

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, cross_validate, RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, chi2, f_classif,
    SelectPercentile, VarianceThreshold, SelectFromModel,
    SequentialFeatureSelector
)
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import Isomap

# Models
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier, PassiveAggressiveClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.calibration import CalibratedClassifierCV

# ------------------- OPTIONAL: XGBoost -------------------
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    print("[Warn] xgboost not available -> XGBoost model will be skipped.")

# ------------------- Imbalanced-learn -------------------
IMB_AVAILABLE = True

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import (
    RandomUnderSampler, TomekLinks, EditedNearestNeighbours, NearMiss,
    ClusterCentroids, CondensedNearestNeighbour, OneSidedSelection,
    NeighbourhoodCleaningRule,
    RepeatedEditedNearestNeighbours, AllKNN,
    InstanceHardnessThreshold
)

# Optional oversampling imports (safe even if ENABLE_SYNTHETIC_SAMPLING=False)
try:
    from imblearn.over_sampling import ADASYN
    from imblearn.combine import SMOTETomek, SMOTEENN
except Exception:
    ADASYN = None
    SMOTETomek = None
    SMOTEENN = None

# ------------------------ MULTI-DATASET CONFIG ------------------------
DATASETS = [
   {
        "name": "RT_IOT2022",
        "path": "/content/drive/MyDrive/Processed_IoT_dataset/RT_IOT2022.csv",
        "target": "Attack_type",
        "drop_cols": ["id.orig_p", "id.resp_p"],
   },

]

# This creates a folder named 'IEEE_Research_Results' in your main Google Drive
BASE_OUTPUT_DIR = Path("/content/drive/MyDrive/IEEE_Research_Results")
BASE_OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30

N_SPLITS = 5
N_REPEATS = 2
N_JOBS = -1

PARALLEL_BACKEND = "loky"  # processes backend
TOPK_FOR_LATEX = 10

PRIMARY_METRIC_COL = "Test_F1_macro"

# Stats / CD
FRIEDMAN_ALPHA = 0.05
ENABLE_CD_DIAGRAM = True
CD_METRIC = "f1_macro"
CD_ALPHA = 0.05
CD_SAVE_DPI = 220

# Feature frequency
ENABLE_FEATURE_FREQUENCY = True
TOPK_FEATURES_FOR_REPORT = 30

# Heavy wrapper selectors
ENABLE_HEAVY = False

# Resume control
START_MODEL_INDEX = 19 # 0=first model, 1=second model, ...

# Synthetic sampling control
ENABLE_SYNTHETIC_SAMPLING = False  # IEEE-friendly if you state "no synthetic sampling"

# Categorical control
ENABLE_CATEGORICAL = True          # OneHotEncode non-numeric features
MAX_OHE_LEVELS = 200               # Drop categorical cols with too many unique values to avoid explosion

# ------------------- NEVER-STOP / FEASIBILITY LIMITS -------------------
# Prevent O(n^2)/O(n^3) methods from stalling big datasets
MAX_SAMPLES_FOR_KERNELPCA  = 200000
MAX_SAMPLES_FOR_ISOMAP     = 150000
MAX_SAMPLES_FOR_KERNEL_SVM = 300000
MAX_SAMPLES_FOR_KNN        = 600000

# OUTPUT_DIR is set per dataset inside main()
OUTPUT_DIR = BASE_OUTPUT_DIR

# ------------------- SAFE EXPORT HELPERS -------------------
def safe_write_latex(df: pd.DataFrame, out_path: Path, **kwargs) -> bool:
    try:
        tex = df.to_latex(**kwargs)
        out_path.write_text(tex, encoding="utf-8")
        return True
    except Exception as e:
        fallback = out_path.with_suffix(".csv")
        df.to_csv(fallback, index=kwargs.get("index", False))
        warn_path = OUTPUT_DIR / "LATEX_EXPORT_WARNINGS.txt"
        with open(warn_path, "a", encoding="utf-8") as f:
            f.write(f"[Warn] LaTeX export failed for {out_path.name}: {repr(e)}\n")
            f.write(f"       Wrote CSV fallback: {fallback.name}\n\n")
        return False

def get_nemenyi_posthoc():
    fn = getattr(sp, "posthoc_nemenyi_reid", None)
    if fn is not None:
        return fn, "posthoc_nemenyi_reid"
    fn = getattr(sp, "posthoc_nemenyi", None)
    if fn is not None:
        return fn, "posthoc_nemenyi"
    return None, "NONE"

# ------------------- CUSTOM TRANSFORMER -------------------
class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drops one of each pair of features with abs(corr) > threshold. Works on dense numeric matrices."""
    def __init__(self, threshold=0.95):
        self.threshold = float(threshold)
        self.to_drop_ = None
        self.n_features_in_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.n_features_in_ = X_df.shape[1]
        corr = X_df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.to_drop_ = [col for col in upper.columns if any(upper[col] > self.threshold)]
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X)
        if self.to_drop_:
            X_df = X_df.drop(columns=self.to_drop_, errors="ignore")
        return X_df.values

# ------------------- DATA LOADING -------------------
def load_data(dataset_cfg):
    # Read the CSV
    df = pd.read_csv(dataset_cfg["path"])

    # STEP 1: Immediately strip whitespace from all column names
    # This turns " Label" into "Label" and " Flow Duration" into "Flow Duration"
    df.columns = df.columns.str.strip()

    # STEP 2: Drop columns (check after stripping)
    for c in dataset_cfg.get("drop_cols", []):
        if c in df.columns:
            df = df.drop(columns=c)

    # STEP 3: Handle Inf and NaN (Mandatory for CIC-IDS2017)
    # The 'Flow Bytes/s' and 'Flow Packets/s' columns often contain 'Infinity'
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    target_col = dataset_cfg["target"]
    if target_col not in df.columns:
        # Debugging aid: shows the first few cleaned columns if it still fails
        raise ValueError(f"TARGET_COL '{target_col}' not found. "
                         f"Cleaned columns: {list(df.columns)[:10]}...")

    y_raw = df[target_col]
    X = df.drop(columns=[target_col])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    # Handle categorical columns if necessary
    if ENABLE_CATEGORICAL and cat_cols:
        kept_cat = []
        for c in cat_cols:
            nun = int(X[c].nunique(dropna=True))
            if nun <= MAX_OHE_LEVELS:
                kept_cat.append(c)
        cat_cols = kept_cat

    if (not ENABLE_CATEGORICAL) and cat_cols:
        X = X[numeric_cols]
        cat_cols = []

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    return X, y, le, numeric_cols, cat_cols

# ------------------- PREPROCESSOR + FEATURE NAMES -------------------
def make_preprocessor(numeric_cols, cat_cols, requires_minmax=False):
    num_scaler = MinMaxScaler() if requires_minmax else StandardScaler()

    transformers = []
    if numeric_cols:
        transformers.append(("num", num_scaler, numeric_cols))

    if ENABLE_CATEGORICAL and cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))

    if not transformers:
        return None

    return ColumnTransformer(transformers=transformers, remainder="drop")

def get_feature_names_from_preprocessor(prep: ColumnTransformer, X_df: pd.DataFrame):
    """
    Returns transformed feature names after ColumnTransformer (including OHE expanded names).
    If anything fails, returns generic names f0..fN-1.
    """
    try:
        names = prep.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        try:
            Xt = prep.fit_transform(X_df)
            return [f"f{i}" for i in range(int(Xt.shape[1]))]
        except Exception:
            return []

# ------------------- MODELS -------------------
def get_all_models(n_classes, rs, n_samples: int):
    models = {
        # Linear
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=rs),
        "Ridge Classifier": RidgeClassifier(alpha=1.0, random_state=rs),
        "SGD (log_loss)": SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=3000, tol=1e-3,
                                        class_weight="balanced", random_state=rs, n_jobs=1),
        "SGD (hinge)": SGDClassifier(loss="hinge", alpha=1e-4, max_iter=3000, tol=1e-3,
                                     class_weight="balanced", random_state=rs, n_jobs=1),
        "Passive-Aggressive": PassiveAggressiveClassifier(C=1.0, max_iter=3000, tol=1e-3,
                                                          class_weight="balanced", random_state=rs),

        # SVM (Linear): more robust convergence
        "LinearSVC": LinearSVC(
            class_weight="balanced",
            dual=False,     # good for n_samples >> n_features
            C=1.0,
            tol=1e-2,       # looser tol => fewer convergence warnings
            max_iter=50000,
            random_state=rs
        ),
        "LinearSVC (Calibrated)": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                dual=False,
                C=1.0,
                tol=1e-2,
                max_iter=50000,
                random_state=rs
            ),
            method="sigmoid",
            cv=2
        ),

        # Discriminant analysis
        "LDA": LinearDiscriminantAnalysis(),
        "QDA": QuadraticDiscriminantAnalysis(reg_param=0.0),

        # Trees / Boosting
        "Random Forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", n_jobs=1, random_state=rs
        ),
        "Extra Trees": ExtraTreesClassifier(n_estimators=700, n_jobs=1, random_state=rs),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=rs),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=400, random_state=rs),

        # Neural / Bayes
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                             early_stopping=True, random_state=rs),
        "GaussianNB": GaussianNB(),
        "BernoulliNB": BernoulliNB(),

        # Lightweight centroid
        "Nearest Centroid": NearestCentroid(),
    }

    # Add KNN only if feasible
    if n_samples <= MAX_SAMPLES_FOR_KNN:
        models["KNN"] = KNeighborsClassifier(n_neighbors=5, weights="distance")
    else:
        print(f"[Info] Skipping KNN (n_samples={n_samples} > {MAX_SAMPLES_FOR_KNN})")

    # Add kernel SVM only if feasible
    if n_samples <= MAX_SAMPLES_FOR_KERNEL_SVM:
        models["SVM (RBF)"] = SVC(kernel="rbf", class_weight="balanced")
        models["SVM (Poly)"] = SVC(kernel="poly", degree=3, class_weight="balanced")
    else:
        print(f"[Info] Skipping kernel SVMs (n_samples={n_samples} > {MAX_SAMPLES_FOR_KERNEL_SVM})")

    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
            num_class=n_classes if n_classes > 2 else None,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            n_estimators=700, learning_rate=0.08, max_depth=6,
            subsample=0.9, colsample_bytree=0.9,
            tree_method="hist",
            random_state=rs, n_jobs=1
        )

    return models

# ------------------- REDUCTIONS -------------------
def get_all_reductions(n_feats, n_samples, rs):
    k_val = min(30, max(1, n_feats - 1))

    reductions = {
        "None": {"type": "none", "transformer": None},

        # Filter / selection
        "VarThreshold(0.01)": {"type": "feature", "transformer": VarianceThreshold(0.01)},
        "CorrFilter(0.95)": {"type": "feature", "transformer": CorrelationFilter(0.95)},
        "CorrFilter(0.90)": {"type": "feature", "transformer": CorrelationFilter(0.90)},

        f"KBest_MI(k={k_val})": {"type": "feature", "transformer": SelectKBest(mutual_info_classif, k=k_val)},
        "SelectPct_F(20%)": {"type": "feature", "transformer": SelectPercentile(f_classif, percentile=20)},
        "SelectPct_F(50%)": {"type": "feature", "transformer": SelectPercentile(f_classif, percentile=50)},
        f"KBest_F(k={k_val})": {"type": "feature", "transformer": SelectKBest(f_classif, k=k_val)},
        f"KBest_chi2(k={k_val})": {"type": "feature", "transformer": SelectKBest(chi2, k=k_val)},

        "L1-LogReg SFM": {"type": "feature", "transformer": SelectFromModel(
            LogisticRegression(penalty="l1", solver="saga", class_weight="balanced",
                               max_iter=4000, random_state=rs),
            threshold="median"
        )},
        "RF SFM": {"type": "feature", "transformer": SelectFromModel(
            RandomForestClassifier(n_estimators=400, n_jobs=1, random_state=rs),
            threshold="median"
        )},
        "ExtraTrees SFM": {"type": "feature", "transformer": SelectFromModel(
            ExtraTreesClassifier(n_estimators=500, n_jobs=1, random_state=rs),
            threshold="median"
        )},

        # Extraction
        "PCA(95% var)": {"type": "feature", "transformer": PCA(n_components=0.95, random_state=rs)},
        "Extract_LDA(max)": {"type": "feature", "transformer": LinearDiscriminantAnalysis(solver="svd")},
    }

    # Auto-skip infeasible reducers on huge n (prevents “never finish”)
    if n_samples <= MAX_SAMPLES_FOR_KERNELPCA:
        reductions["KernelPCA(rbf, n=30)"] = {
            "type": "feature",
            "transformer": KernelPCA(
                n_components=min(30, n_feats),
                n_jobs=1,
                kernel="rbf",
                fit_inverse_transform=False,
                random_state=rs
            )
        }
    else:
        print(f"[Info] Skipping KernelPCA (n_samples={n_samples} > {MAX_SAMPLES_FOR_KERNELPCA})")

    if n_samples <= MAX_SAMPLES_FOR_ISOMAP:
        reductions["Isomap(n=20)"] = {"type": "feature", "transformer": Isomap(n_components=min(20, n_feats), n_jobs=1)}
    else:
        print(f"[Info] Skipping Isomap (n_samples={n_samples} > {MAX_SAMPLES_FOR_ISOMAP})")

    if ENABLE_HEAVY:
        reductions.update({
            "SFS(LogReg,k=20)": {"type": "feature", "transformer": SequentialFeatureSelector(
                LogisticRegression(max_iter=4000, class_weight="balanced", random_state=rs),
                n_features_to_select=min(20, max(1, n_feats - 1)),
                direction="forward",
                n_jobs=1
            )}
        })

    # Instance reductions (sampling)
    if IMB_AVAILABLE:
        reductions.update({
            # Under-sampling (IEEE-safe)
            "UnderSample(auto)": {"type": "sampler", "transformer": RandomUnderSampler(sampling_strategy='majority', random_state=rs)},
            "TomekLinks": {"type": "sampler", "transformer": TomekLinks()},
            "ENN": {"type": "sampler", "transformer": EditedNearestNeighbours(n_neighbors=3)},
            "RENN": {"type": "sampler", "transformer": RepeatedEditedNearestNeighbours(n_neighbors=3)},
            "AllKNN": {"type": "sampler", "transformer": AllKNN(n_neighbors=3)},
            "NearMiss(1)": {"type": "sampler", "transformer": NearMiss(version=1)},
            "NearMiss(2)": {"type": "sampler", "transformer": NearMiss(version=2)},
            "NearMiss(3)": {"type": "sampler", "transformer": NearMiss(version=3)},
            "CNN": {"type": "sampler", "transformer": CondensedNearestNeighbour(random_state=rs)},
            "OSS": {"type": "sampler", "transformer": OneSidedSelection(random_state=rs)},
            "NCR": {"type": "sampler", "transformer": NeighbourhoodCleaningRule()},
            "IHT": {"type": "sampler", "transformer": InstanceHardnessThreshold(random_state=rs)},
            "ClusterCentroids": {"type": "sampler", "transformer": ClusterCentroids(random_state=rs)},
        })

        if ENABLE_SYNTHETIC_SAMPLING:
            if (ADASYN is None) or (SMOTETomek is None) or (SMOTEENN is None):
                print("[Warn] Synthetic sampling requested but ADASYN/SMOTETomek/SMOTEENN not available.")
            else:
                reductions.update({
                    "SMOTE": {"type": "sampler", "transformer": SMOTE(random_state=rs)},
                    "ADASYN": {"type": "sampler", "transformer": ADASYN(random_state=rs)},
                    "SMOTETomek": {"type": "sampler", "transformer": SMOTETomek(random_state=rs)},
                    "SMOTEENN": {"type": "sampler", "transformer": SMOTEENN(random_state=rs)},
                })
    else:
        print("[Warn] imbalanced-learn not available -> sampler reductions skipped.")

    return reductions

# ------------------- PIPELINE BUILDER -------------------
def build_pipeline(model_name: str, model, reduction_name: str, reduction_obj: dict, preprocessor):
    """
    IEEE-friendly ordering:
      1) preprocessor (scaling + optional OHE)
      2) constant-feature removal (VarianceThreshold(0.0))  <-- KEY FIX
      3) sampler (if any)
      4) feature reducer / extractor (if any)
      5) estimator
    """
    steps = []
    reducer = reduction_obj["transformer"]
    rtype = reduction_obj["type"]

    is_feature = (rtype == "feature")
    is_sampler = (rtype == "sampler")

    if preprocessor is not None:
        steps.append(("prep", preprocessor))
        steps.append(("vt0", VarianceThreshold(0.0)))  # <- drops constant cols in each CV fold

    if is_sampler:
        if not IMB_AVAILABLE:
            raise RuntimeError("Sampler requested but imbalanced-learn not available.")
        steps.append((reduction_name, reducer))

    if is_feature and reducer is not None:
        steps.append((reduction_name, reducer))

    steps.append((model_name, model))

    PipelineCls = ImbPipeline if (is_sampler and IMB_AVAILABLE) else SkPipeline
    return PipelineCls(steps)

# ------------------- FEATURE NAME RECOVERY FOR FREQUENCY -------------------
def _get_support_mask_from_reducer(reducer):
    if reducer is None:
        return None
    if hasattr(reducer, "get_support"):
        try:
            m = reducer.get_support()
            if m is not None:
                return np.array(m, dtype=bool)
        except Exception:
            pass
    return None

def extract_selected_feature_names(pipe, model_name: str, X_train: pd.DataFrame, y_train: np.ndarray, reduction_name: str):
    """
    Works best for selectors that provide get_support(). For extractors (PCA/LDA/KernelPCA/Isomap), returns [].
    Uses transformed feature names from ColumnTransformer.
    """
    pre_steps = []
    reducer_obj = None
    for step_name, step_obj in pipe.steps:
        if step_name == model_name:
            break
        pre_steps.append((step_name, step_obj))
        if step_name == reduction_name:
            reducer_obj = step_obj

    if reducer_obj is None:
        return []

    if isinstance(reducer_obj, (PCA, KernelPCA, Isomap, LinearDiscriminantAnalysis)):
        return []

    prep = None
    for n, o in pre_steps:
        if n == "prep":
            prep = o

    try:
        tmp = SkPipeline(pre_steps).fit(X_train, y_train)
        red = tmp.named_steps.get(reduction_name, None)
        if red is None:
            return []
        mask = _get_support_mask_from_reducer(red)
        if mask is None:
            return []

        if prep is None:
            cols = list(X_train.columns)
            if len(mask) != len(cols):
                return []
            return [cols[i] for i, keep in enumerate(mask) if keep]

        feat_names = get_feature_names_from_preprocessor(prep, X_train)
        if not feat_names or len(mask) != len(feat_names):
            return []
        return [feat_names[i] for i, keep in enumerate(mask) if keep]
    except Exception:
        return []

# ------------------- FEATURE/SAMPLE COUNTING -------------------
def compute_n_features_after(pipe, model_name: str, X_train: pd.DataFrame, y_train: np.ndarray):
    pre_steps = []
    for step_name, step_obj in pipe.steps:
        if step_name == model_name:
            break
        pre_steps.append((step_name, step_obj))

    if not pre_steps:
        return int(X_train.shape[1])

    has_sampler = IMB_AVAILABLE and any(hasattr(obj, "fit_resample") for _, obj in pre_steps)
    pre_pipe = (ImbPipeline if has_sampler else SkPipeline)(pre_steps)

    try:
        if has_sampler:
            Xt, yt = pre_pipe.fit_resample(X_train, y_train)
        else:
            Xt = pre_pipe.fit_transform(X_train, y_train)

        if hasattr(Xt, "shape") and getattr(Xt, "ndim", 2) == 2:
            return int(Xt.shape[1])
    except Exception:
        pass

    return int(X_train.shape[1])

def compute_n_train_after_sampler(reduction_obj: dict, X_train: pd.DataFrame, y_train: np.ndarray):
    if reduction_obj.get("type") != "sampler" or not IMB_AVAILABLE:
        return int(X_train.shape[0])
    try:
        Xs, ys = reduction_obj["transformer"].fit_resample(X_train, y_train)
        return int(Xs.shape[0])
    except Exception:
        return int(X_train.shape[0])

# ------------------- STATS: FRIEDMAN + NEMENYI (paired splits) -------------------
def _paired_finite_matrix(cv_split_scores: dict):
    usable = {r: s for r, s in cv_split_scores.items() if s is not None and len(s) > 1}
    if len(usable) < 3:
        return None, None
    L = min(len(v) for v in usable.values())
    methods = sorted(usable.keys())
    S = np.vstack([np.asarray(usable[m][:L], dtype=float) for m in methods]).T  # L x k
    mask = np.all(np.isfinite(S), axis=1)
    S = S[mask]
    if S.shape[0] < 2 or S.shape[1] < 3:
        return None, None
    return methods, S

def conduct_stats_from_cv_splits(cv_split_scores: dict, model_safe: str, metric: str, alpha: float = 0.05):
    out_path = OUTPUT_DIR / f"STATS_{model_safe}.txt"
    methods, S = _paired_finite_matrix(cv_split_scores)
    if methods is None:
        out_path.write_text(
            f"Not enough reductions with finite paired CV splits for metric={metric}.\n",
            encoding="utf-8"
        )
        return

    samples = [S[:, j] for j in range(S.shape[1])]
    stat, p = friedmanchisquare(*samples)

    posthoc_fn, posthoc_name = get_nemenyi_posthoc()

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Friedman test (paired CV splits)\n")
        f.write(f"Model: {model_safe}\n")
        f.write(f"Metric: {metric}\n")
        f.write(f"N (paired splits): {S.shape[0]}\n")
        f.write(f"k (reductions): {S.shape[1]}\n")
        f.write(f"Statistic: {stat:.6f}\n")
        f.write(f"p-value: {p:.10f}\n\n")

        if p < alpha:
            f.write(f"Significant differences (p < {alpha}). Nemenyi post-hoc ({posthoc_name}):\n\n")
            long_df = pd.DataFrame({
                "Score": S.reshape(-1),
                "Group": np.repeat(methods, S.shape[0])
            })

            if posthoc_fn is None:
                f.write("ERROR: scikit-posthocs does not provide a Nemenyi posthoc function.\n")
                f.write("Fix: pip install -U scikit-posthocs\n")
                return

            ph = posthoc_fn(long_df, val_col="Score", group_col="Group")
            f.write(ph.to_string())
            f.write("\n")
        else:
            f.write(f"No significant differences at alpha={alpha}.\n")

# ------------------- CD diagram -------------------
def _nemenyi_cd(k: int, N: int, alpha: float = 0.05):
    q_alpha = None
    try:
        from scipy.stats import studentized_range
        q_alpha = float(studentized_range.ppf(1 - alpha, k, np.inf))
    except Exception:
        q_alpha = 3.314 if k <= 10 else 3.6
    return q_alpha * np.sqrt(k * (k + 1) / (6.0 * N))

def plot_cd_diagram(avg_ranks: pd.Series, cd: float, title: str, out_path: Path):
    methods = list(avg_ranks.sort_values().index)
    ranks = avg_ranks.loc[methods].values

    fig, ax = plt.subplots(figsize=(max(9, 0.35 * len(methods)), 3.8))
    ax.set_title(title)
    ax.set_xlabel("Average rank (lower is better)")
    ax.set_yticks([])
    ax.set_xlim(0.5, max(ranks) + 0.8)

    y0 = 1.0
    for m, r in zip(methods, ranks):
        ax.plot([r], [y0], marker="o")
        ax.text(r, y0 - 0.08, m, rotation=45, ha="right", va="top", fontsize=9)

    x_cd_start = 0.8
    y_cd = 1.35
    ax.plot([x_cd_start, x_cd_start + cd], [y_cd, y_cd], lw=3)
    ax.text(x_cd_start + cd / 2, y_cd + 0.05, f"CD={cd:.3f}", ha="center", va="bottom")

    y_group = 1.22
    for i in range(len(ranks)):
        j = i
        while j + 1 < len(ranks) and (ranks[j + 1] - ranks[i] <= cd):
            j += 1
        if j > i:
            ax.plot([ranks[i], ranks[j]], [y_group, y_group], lw=4, solid_capstyle="round")
            y_group += 0.06

    ax.set_ylim(0.65, 1.55)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=CD_SAVE_DPI, bbox_inches="tight")
    plt.close(fig)

def run_cd_diagram(cv_split_scores: dict, model_safe: str, metric: str = "f1_macro", alpha: float = 0.05):
    methods, S = _paired_finite_matrix(cv_split_scores)
    if methods is None:
        return

    # Ranks per split (higher score => better rank 1)
    ranks = np.zeros_like(S)
    for i in range(S.shape[0]):
        order = np.argsort(-S[i, :])
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(1, len(order) + 1)
        ranks[i, :] = r

    avg_ranks = pd.Series(ranks.mean(axis=0), index=methods).sort_values()
    cd = _nemenyi_cd(k=len(methods), N=S.shape[0], alpha=alpha)

    out_png = OUTPUT_DIR / f"CD_{metric}_{model_safe}.png"
    title = f"CD Diagram (Nemenyi α={alpha}) — {model_safe} — CV {metric}"
    plot_cd_diagram(avg_ranks, cd, title, out_png)

    out_csv = OUTPUT_DIR / f"CD_AVG_RANKS_{metric}_{model_safe}.csv"
    avg_ranks.reset_index().rename(columns={"index": "Reduction", 0: "AvgRank"}).to_csv(out_csv, index=False)

# ------------------- Feature frequency -------------------
def export_feature_frequency(feature_freq: pd.Series, out_csv: Path, out_tex: Path, topk: int = 30):
    df = feature_freq.reset_index()
    df.columns = ["Feature", "Score"]
    df = df.sort_values("Score", ascending=False).reset_index(drop=True)
    df.to_csv(out_csv, index=False)

    top = df.head(topk).copy()
    top["Score"] = top["Score"].map(lambda x: f"{float(x):.6f}")
    safe_write_latex(top, out_tex, index=False, escape=True)

def plot_top_features(feature_freq: pd.Series, title: str, out_path: Path, topk: int = 30):
    top = feature_freq.sort_values(ascending=False).head(topk)
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(10, max(4, 0.25 * len(top))))
    ax.barh(list(reversed(top.index.tolist())), list(reversed(top.values.tolist())))
    ax.set_title(title)
    ax.set_xlabel("Frequency score")
    plt.tight_layout()
    fig.savefig(out_path, dpi=CD_SAVE_DPI, bbox_inches="tight")
    plt.close(fig)

def run_feature_frequency(selected_features_by_reduction: dict, weights_by_reduction: dict, model_safe: str):
    rows = [(r, feats) for r, feats in selected_features_by_reduction.items() if feats]
    if not rows:
        return

    # Unweighted
    counts = {}
    for r, feats in rows:
        for f in feats:
            counts[f] = counts.get(f, 0.0) + 1.0
    freq_un = pd.Series(counts).sort_values(ascending=False)

    # Weighted
    wcounts = {}
    for r, feats in rows:
        w = float(weights_by_reduction.get(r, 1.0))
        for f in feats:
            wcounts[f] = wcounts.get(f, 0.0) + w
    freq_w = pd.Series(wcounts).sort_values(ascending=False)

    export_feature_frequency(
        freq_un,
        OUTPUT_DIR / f"FEATURE_FREQ_UNWEIGHTED_{model_safe}.csv",
        OUTPUT_DIR / f"TOP{TOPK_FEATURES_FOR_REPORT}_FEATURE_FREQ_UNWEIGHTED_{model_safe}.tex",
        topk=TOPK_FEATURES_FOR_REPORT
    )
    plot_top_features(
        freq_un,
        f"Top-{TOPK_FEATURES_FOR_REPORT} Feature Frequency (Unweighted) — {model_safe}",
        OUTPUT_DIR / f"TOP{TOPK_FEATURES_FOR_REPORT}_FEATURE_FREQ_UNWEIGHTED_{model_safe}.png",
        topk=TOPK_FEATURES_FOR_REPORT
    )

    export_feature_frequency(
        freq_w,
        OUTPUT_DIR / f"FEATURE_FREQ_WEIGHTED_{model_safe}.csv",
        OUTPUT_DIR / f"TOP{TOPK_FEATURES_FOR_REPORT}_FEATURE_FREQ_WEIGHTED_{model_safe}.tex",
        topk=TOPK_FEATURES_FOR_REPORT
    )
    plot_top_features(
        freq_w,
        f"Top-{TOPK_FEATURES_FOR_REPORT} Feature Frequency (Weighted) — {model_safe}",
        OUTPUT_DIR / f"TOP{TOPK_FEATURES_FOR_REPORT}_FEATURE_FREQ_WEIGHTED_{model_safe}.png",
        topk=TOPK_FEATURES_FOR_REPORT
    )

# ------------------- Best model report (TXT + PNG) -------------------
def save_best_report_and_confusion(best_pipe, model_safe: str, model_name: str, best_reduction: str,
                                   X_train, y_train, X_test, y_test, le: LabelEncoder,
                                   best_row: dict):
    with parallel_backend(PARALLEL_BACKEND):
        best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    labels = sorted(np.unique(y_test))
    target_names = list(le.inverse_transform(labels))

    report_txt = classification_report(y_test, y_pred, target_names=target_names)

    out_txt = OUTPUT_DIR / f"BEST_REPORT_{model_safe}.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Best Configuration Report\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Best Reduction: {best_reduction}\n\n")
        f.write("Best-row summary (from leaderboard):\n")
        for k, v in best_row.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nClassification Report:\n")
        f.write(report_txt)

    out_png = OUTPUT_DIR / f"BEST_CONFUSION_{model_safe}.png"
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=target_names,
        ax=ax,
        xticks_rotation=45
    )
    ax.set_title(f"Confusion Matrix — {model_name} + {best_reduction}")
    plt.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

# ------------------- MAIN -------------------
def main():
    print("--- IEEE IoT Research Pipeline Started (Multi-Dataset Full Reporting) ---")

    for ds in DATASETS:
        ds_name = ds["name"]
        ds_out = BASE_OUTPUT_DIR / ds_name
        ds_out.mkdir(exist_ok=True, parents=True)

        global OUTPUT_DIR
        OUTPUT_DIR = ds_out

        print(f"\n================ DATASET: {ds_name} ================\n")
        X, y, le, numeric_cols, cat_cols = load_data(ds)
        print(f"[Data] X={X.shape}, classes={len(le.classes_)} | numeric={len(numeric_cols)} cat={len(cat_cols)}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )

        n_train = int(X_train.shape[0])

        models = get_all_models(n_classes=len(le.classes_), rs=RANDOM_STATE, n_samples=n_train)
        reductions = get_all_reductions(n_feats=X.shape[1], n_samples=n_train, rs=RANDOM_STATE)

        cv = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
        )

        scoring = [
            "accuracy",
            "balanced_accuracy",
            "f1_macro",
            "f1_weighted",
            "precision_weighted",
            "recall_weighted",
        ]

        model_items = list(models.items())
        if START_MODEL_INDEX < 0 or START_MODEL_INDEX >= len(model_items):
            raise ValueError(f"START_MODEL_INDEX={START_MODEL_INDEX} out of range (0..{len(model_items)-1})")

        print(f"[Resume] Total models: {len(model_items)} | Starting from index {START_MODEL_INDEX} "
              f"({model_items[START_MODEL_INDEX][0]})")

        master_list = []

        for idx, (m_name, m_obj) in enumerate(model_items):
            if idx < START_MODEL_INDEX:
                continue

            print(f"\n[MODEL] {m_name}")
            model_rows = []

            cv_split_scores_for_stats = {}
            selected_features_by_reduction = {}

            for r_name, r_info in reductions.items():
                if r_info["type"] == "sampler" and not IMB_AVAILABLE:
                    continue

                try:
                    reducer = r_info["transformer"]
                    requires_minmax = bool(getattr(reducer, "score_func", None) is chi2)
                    preprocessor = make_preprocessor(numeric_cols, cat_cols, requires_minmax=requires_minmax)

                    pipe = build_pipeline(m_name, m_obj, r_name, r_info, preprocessor)

                    with parallel_backend(PARALLEL_BACKEND):
                        cv_res = cross_validate(
                            pipe,
                            X_train, y_train,
                            cv=cv,
                            scoring=scoring,
                            n_jobs=N_JOBS,
                            return_train_score=False,
                            error_score=np.nan   # <- NEVER-STOP: fold failures become NaN
                        )

                    metric_key = f"test_{CD_METRIC}"
                    cv_split_scores_for_stats[r_name] = (
                        np.array(cv_res[metric_key], dtype=float) if metric_key in cv_res else None
                    )

                    # Fit + test
                    t0 = time.time()
                    with parallel_backend(PARALLEL_BACKEND):
                        pipe.fit(X_train, y_train)
                    fit_time = time.time() - t0

                    t1 = time.time()
                    y_pred = pipe.predict(X_test)
                    score_time = time.time() - t1

                    test_acc = accuracy_score(y_test, y_pred)
                    test_balacc = balanced_accuracy_score(y_test, y_pred)
                    test_f1m = f1_score(y_test, y_pred, average="macro")
                    test_f1w = f1_score(y_test, y_pred, average="weighted")
                    test_precw = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                    test_recw = recall_score(y_test, y_pred, average="weighted", zero_division=0)

                    # NaN-safe mean/std
                    def mean_std(arr):
                        arr = np.asarray(arr, dtype=float)
                        arr = arr[np.isfinite(arr)]
                        if arr.size == 0:
                            return float("nan"), float("nan")
                        return float(np.mean(arr)), float(np.std(arr, ddof=1) if arr.size > 1 else 0.0)

                    acc_m, acc_s = mean_std(cv_res["test_accuracy"])
                    bal_m, bal_s = mean_std(cv_res["test_balanced_accuracy"])
                    f1m_m, f1m_s = mean_std(cv_res["test_f1_macro"])
                    f1w_m, f1w_s = mean_std(cv_res["test_f1_weighted"])
                    pw_m, pw_s = mean_std(cv_res["test_precision_weighted"])
                    rw_m, rw_s = mean_std(cv_res["test_recall_weighted"])

                    n_feats_after = compute_n_features_after(pipe, m_name, X_train, y_train)
                    n_train_after = compute_n_train_after_sampler(r_info, X_train, y_train)

                    # Feature frequency: selectors only (extractors return [])
                    if ENABLE_FEATURE_FREQUENCY and r_info["type"] == "feature":
                        selected_features_by_reduction[r_name] = extract_selected_feature_names(
                            pipe, m_name, X_train, y_train, r_name
                        )
                    else:
                        selected_features_by_reduction[r_name] = []

                    row = {
                        "Dataset": ds_name,
                        "Model": m_name,
                        "Reduction": r_name,

                        "CV Acc (mean)": acc_m, "CV Acc (std)": acc_s,
                        "CV BalAcc (mean)": bal_m, "CV BalAcc (std)": bal_s,
                        "CV F1_macro (mean)": f1m_m, "CV F1_macro (std)": f1m_s,
                        "CV F1_weighted (mean)": f1w_m, "CV F1_weighted (std)": f1w_s,
                        "CV Prec_w (mean)": pw_m, "CV Prec_w (std)": pw_s,
                        "CV Rec_w (mean)": rw_m, "CV Rec_w (std)": rw_s,

                        "Test_Acc": float(test_acc),
                        "Test_BalAcc": float(test_balacc),
                        "Test_F1_macro": float(test_f1m),
                        "Test_F1_weighted": float(test_f1w),
                        "Test_Prec_w": float(test_precw),
                        "Test_Rec_w": float(test_recw),

                        "Fit_time(s)": float(fit_time),
                        "Score_time(s)": float(score_time),

                        "#Features": int(n_feats_after),
                        "#TrainSamples": int(n_train_after),
                    }
                    model_rows.append(row)

                    print(f"  ✓ {r_name:24s}  Test_F1m={test_f1m:.4f}", end="\r")

                except Exception as e:
                    # NEVER-STOP: record failure and continue
                    print(f"\n  ✗ Failed reduction '{r_name}': {e}")
                    cv_split_scores_for_stats[r_name] = None
                    selected_features_by_reduction[r_name] = []

            if not model_rows:
                print(f"[Warn] No successful reductions for model: {m_name}")
                continue

            res_df = pd.DataFrame(model_rows).sort_values(
                by=[PRIMARY_METRIC_COL, "Test_Acc", "Test_F1_weighted"],
                ascending=False
            ).reset_index(drop=True)

            m_safe = m_name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").replace("-", "_")

            # Detailed CSV
            res_df.to_csv(OUTPUT_DIR / f"DETAILED_{m_safe}.csv", index=False)

            # Top-K LaTeX
            safe_write_latex(
                res_df.head(TOPK_FOR_LATEX),
                OUTPUT_DIR / f"TABLE_TOP{TOPK_FOR_LATEX}_{m_safe}.tex",
                index=False, float_format="%.4f", escape=True
            )

            # Best config JSON
            best_row = res_df.iloc[0].to_dict()
            (OUTPUT_DIR / f"BEST_CONFIG_{m_safe}.json").write_text(
                json.dumps(best_row, indent=2),
                encoding="utf-8"
            )

            # Stats + CD (robust to NaNs)
            conduct_stats_from_cv_splits(
                cv_split_scores_for_stats, model_safe=m_safe, metric=CD_METRIC, alpha=FRIEDMAN_ALPHA
            )
            if ENABLE_CD_DIAGRAM:
                run_cd_diagram(cv_split_scores_for_stats, model_safe=m_safe, metric=CD_METRIC, alpha=CD_ALPHA)

            # Feature frequency (weighted by Test_F1_macro)
            if ENABLE_FEATURE_FREQUENCY:
                weights = {r["Reduction"]: float(r.get("Test_F1_macro", 1.0)) for _, r in res_df.iterrows()}
                run_feature_frequency(selected_features_by_reduction, weights, model_safe=m_safe)

            # Best report + confusion
            best_reduction = best_row["Reduction"]
            reducer = reductions[best_reduction]["transformer"]
            requires_minmax = bool(getattr(reducer, "score_func", None) is chi2)
            preprocessor = make_preprocessor(numeric_cols, cat_cols, requires_minmax=requires_minmax)
            best_pipe = build_pipeline(m_name, m_obj, best_reduction, reductions[best_reduction], preprocessor)

            save_best_report_and_confusion(
                best_pipe, m_safe, m_name, best_reduction,
                X_train, y_train, X_test, y_test, le,
                best_row
            )

            master_list.append(best_row)

            print(f"\n  [Saved] {ds_name}: DETAILED_{m_safe}.csv | BEST_REPORT_{m_safe}.txt | STATS_{m_safe}.txt")
            if ENABLE_CD_DIAGRAM:
                print(f"          CD_{CD_METRIC}_{m_safe}.png | CD_AVG_RANKS_{CD_METRIC}_{m_safe}.csv")
            if ENABLE_FEATURE_FREQUENCY:
                print(f"          FEATURE_FREQ_(UN/WEIGHTED)_{m_safe}.csv + TOP{TOPK_FEATURES_FOR_REPORT}_*.tex/.png")

        # Dataset master leaderboard
        if master_list:
            master_df = pd.DataFrame(master_list).sort_values(
                by=[PRIMARY_METRIC_COL, "Test_Acc", "Test_F1_weighted"],
                ascending=False
            ).reset_index(drop=True)

            master_df.to_csv(OUTPUT_DIR / "MASTER_LEADERBOARD.csv", index=False)
            safe_write_latex(
                master_df,
                OUTPUT_DIR / "MASTER_SUMMARY.tex",
                index=False, float_format="%.4f", escape=True
            )

            print(f"\nSUCCESS: Dataset '{ds_name}' results generated in: {OUTPUT_DIR.resolve()}")
        else:
            print(f"\n[Info] Nothing processed for dataset '{ds_name}' (check START_MODEL_INDEX).")

if __name__ == "__main__":
    main()
