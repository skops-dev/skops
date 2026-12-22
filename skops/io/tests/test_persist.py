import importlib
import inspect
import io
import json
import operator
import re
import struct
import sys
import tracemalloc
import warnings
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, time, timedelta, timezone
from functools import partial, wraps
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pytest
import sklearn
from scipy import sparse, special, stats
from sklearn.base import BaseEstimator, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_sample_images, make_classification, make_regression
from sklearn.decomposition import SparseCoder
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.exceptions import SkipTestWarning
from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
    KFold,
    RandomizedSearchCV,
    ShuffleSplit,
    check_cv,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    Normalizer,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.svm import SVC, SVR, NuSVC, NuSVR, OneClassSVM
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import Bunch, all_estimators, check_random_state
from sklearn.utils._testing import SkipTest, set_random_state
from sklearn.utils.estimator_checks import (
    _enforce_estimator_tags_X,
    _enforce_estimator_tags_y,
    _get_check_estimator_ids,
)
from sklearn.utils.fixes import parse_version, sp_version

import skops
from skops.io import dump, dumps, get_untrusted_types, load, loads, visualize
from skops.io._audit import NODE_TYPE_MAPPING, Node, get_tree
from skops.io._general import dict_get_state, list_get_state, set_get_state
from skops.io._numpy import _read_npy_dtype
from skops.io._protocol import PROTOCOL
from skops.io._sklearn import UNSUPPORTED_TYPES, loss_get_state
from skops.io._trusted_types import (
    _SKLEARN_LIBSVM_VALIDATED_VERSION,
    CONTAINER_TYPE_NAMES,
    NUMPY_DTYPE_TYPE_NAMES,
    NUMPY_UFUNC_TYPE_NAMES,
    PRIMITIVE_TYPE_NAMES,
    SCIPY_UFUNC_TYPE_NAMES,
    SKLEARN_ESTIMATOR_TYPE_NAMES,
    SKLEARN_UNTRUSTED_ESTIMATOR_TYPE_NAMES,
    _sklearn_validates_libsvm_load,
)
from skops.io._utils import (
    LoadContext,
    _get_state,
    get_module,
    get_state,
    get_type_name,
    gettype,
)
from skops.io.exceptions import (
    UNTRUSTED_TYPE_REASONS,
    UnsupportedTypeException,
    UntrustedTypesFoundException,
)
from skops.io.tests._utils import (
    assert_method_outputs_equal,
    assert_params_equal,
    make_load_context,
    make_save_context,
)
from skops.utils._fixes import (
    construct_instances,
    get_sparray_type,
    get_sparse_container,
    get_tags,
    sklearn_forces_sparray,
    sklearn_sparse_output,
    suppress_spmatrix_deprecation,
)

# Preferred scipy sparse container: a sparse *array* on scipy versions that
# provide the sparray API (avoids scipy 2.0's spmatrix deprecation), else a
# sparse matrix. Used wherever a test just needs some sparse data.
SPARSE_CONTAINER = get_sparse_container("csr")

# Default settings for X
N_SAMPLES = 120
N_FEATURES = 20


@pytest.fixture(autouse=True)
def sklearn_sparse_arrays():
    # On scipy 2.0, constructing scipy sparse *matrices* emits a
    # DeprecationWarning (which the test suite turns into an error). scikit-learn
    # 1.9+ can emit sparse *arrays* instead via the ``sparse_interface`` config;
    # enable it for every test so sklearn-produced sparse data doesn't trip the
    # deprecation. This is a no-op on older scikit-learn.
    with sklearn_sparse_output():
        yield


@pytest.fixture(autouse=True, scope="module")
def debug_dispatch_functions():
    # Patch the get_state and get_tree methods to add some sanity checks on
    # them. Specifically, we test that the arguments of the functions all follow
    # the same pattern to enforce consistency and that the "state" is either a
    # dict with specified keys or a primitive type.

    def debug_get_state(func):
        # Check consistency of argument names, output type, and that the output,
        # if a dict, has certain keys, or if not a dict, is a primitive type.
        signature = inspect.signature(func)
        assert list(signature.parameters.keys()) == ["obj", "save_context"]

        @wraps(func)
        def wrapper(obj, save_context):
            # NB: __id__ set in main 'get_state' func, so no check here
            result = func(obj, save_context)

            assert "__class__" in result
            assert "__module__" in result
            assert "__loader__" in result

            return result

        return wrapper

    def debug_get_tree(node_cls: type[Node]) -> type[Node]:
        # check consistency of argument names and input type
        signature = inspect.signature(node_cls)
        assert list(signature.parameters.keys()) == ["state", "load_context", "trusted"]

        class DebugNode(node_cls):
            def __init__(self, state, load_context, trusted=None):
                assert "__class__" in state
                assert "__module__" in state
                assert "__loader__" in state
                assert "__id__" in state
                assert isinstance(load_context, LoadContext)

                super().__init__(state, load_context, trusted)

        # keep the identity of the wrapped node class, like ``wraps`` would
        DebugNode.__name__ = node_cls.__name__
        DebugNode.__qualname__ = node_cls.__qualname__
        DebugNode.__module__ = node_cls.__module__
        return DebugNode

    modules = ["._general", "._numpy", "._scipy", "._sklearn"]
    for module_name in modules:
        # overwrite exposed functions for get_state and get_tree
        module = importlib.import_module(module_name, package="skops.io")
        for cls, method in getattr(module, "GET_STATE_DISPATCH_FUNCTIONS", []):
            _get_state.register(cls)(debug_get_state(method))
        for key, method in NODE_TYPE_MAPPING.copy().items():
            NODE_TYPE_MAPPING[key] = debug_get_tree(method)


def _tested_estimators(type_filter=None):
    for name, Estimator in all_estimators(type_filter=type_filter):
        if Estimator in UNSUPPORTED_TYPES:
            continue

        try:
            # suppress warnings here for skipped estimators.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=SkipTestWarning,
                    message="Can't instantiate estimator",
                )
                if name == "QuantileRegressor" and sp_version >= parse_version(
                    "1.11.0"
                ):
                    # The solver "interior-point" (the default solver in
                    # scikit-learn < 1.4.0) is not available in scipy >= 1.11.0. The
                    # default solver will be "highs" from scikit-learn >= 1.4.0.
                    # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html
                    estimators = construct_instances(partial(Estimator, solver="highs"))
                elif name == "SparseCoder":
                    dictionary = np.random.randint(-2, 3, size=(5, N_FEATURES)).astype(
                        float
                    )
                    estimators = [
                        SparseCoder(
                            dictionary=dictionary,
                            transform_algorithm="lasso_lars",
                        )
                    ]
                elif name == "QuadraticDiscriminantAnalysis":
                    estimators = [QuadraticDiscriminantAnalysis(reg_param=1.0)]
                else:
                    estimators = construct_instances(Estimator)

                for estimator in estimators:
                    # with the kind of data we pass, it needs to be 1 for the few
                    # estimators which have this.
                    if "n_components" in estimator.get_params():
                        estimator.set_params(n_components=1)
                        # Then n_best needs to be <= n_components
                        if "n_best" in estimator.get_params():
                            estimator.set_params(n_best=1)
                    if "patch_size" in estimator.get_params():
                        # set patch size to fix PatchExtractor test.
                        estimator.set_params(patch_size=(3, 3))
                    if "skewedness" in estimator.get_params():
                        # prevent data generation errors for SkewedChi2Sampler
                        estimator.set_params(skewedness=20)
                    if estimator.__class__.__name__ == "GraphicalLasso":
                        # prevent data generation errors
                        estimator.set_params(alpha=1)
                    if estimator.__class__.__name__ == "GraphicalLassoCV":
                        # prevent data generation errors
                        estimator.set_params(alphas=[1, 2])
        except SkipTest:
            continue

        yield estimator

    # nested Pipeline & FeatureUnion
    # fmt: off
    yield Pipeline([
        ("features", FeatureUnion([
            ("scaler", StandardScaler()),
            ("scaled-poly", Pipeline([
                ("polys", FeatureUnion([
                    ("poly1", PolynomialFeatures()),
                    ("poly2", PolynomialFeatures(degree=3, include_bias=False))
                ])),
                ("scale", MinMaxScaler()),
            ])),
        ])),
        ("clf", LogisticRegression(random_state=0, solver="liblinear")),
    ])
    # fmt: on

    # FunctionTransformer with numpy functions
    yield FunctionTransformer(
        func=np.sqrt,
        inverse_func=np.square,
    )

    # FunctionTransformer with scipy functions - problem is that they look like
    # numpy ufuncs
    yield FunctionTransformer(
        func=special.erf,
        inverse_func=special.erfinv,
    )

    # partial functions should be supported
    yield FunctionTransformer(
        func=partial(np.add, 10),
        inverse_func=partial(np.add, -10),
    )

    yield KNeighborsClassifier(algorithm="kd_tree")
    yield KNeighborsRegressor(algorithm="ball_tree")

    yield ColumnTransformer(
        [
            ("norm1", Normalizer(norm="l1"), [0]),
            ("norm2", Normalizer(norm="l1"), [1, 2]),
            ("norm3", Normalizer(norm="l1"), [True] + (N_FEATURES - 1) * [False]),
            ("norm4", Normalizer(norm="l1"), np.array([1, 2])),
            ("norm5", Normalizer(norm="l1"), slice(3)),
            ("norm6", Normalizer(norm="l1"), slice(-10, -3, 2)),
        ],
    )

    yield GridSearchCV(
        LogisticRegression(random_state=0, solver="liblinear"),
        {"C": [1, 2, 3, 4, 5]},
    )

    yield HalvingGridSearchCV(
        LogisticRegression(random_state=0, solver="liblinear"),
        {"C": [1, 2, 3, 4, 5]},
    )

    yield HalvingRandomSearchCV(
        LogisticRegression(random_state=0, solver="liblinear"),
        {"C": [1, 2, 3, 4, 5]},
    )

    yield RandomizedSearchCV(
        LogisticRegression(random_state=0, solver="liblinear"),
        {"C": [1, 2, 3, 4, 5]},
        n_iter=3,
    )


def _tested_ufuncs():
    for full_name in SCIPY_UFUNC_TYPE_NAMES + NUMPY_UFUNC_TYPE_NAMES:
        module_name, _, ufunc_name = full_name.rpartition(".")
        yield gettype(module_name=module_name, cls_or_func=ufunc_name)


def _tested_types():
    for full_name in (
        PRIMITIVE_TYPE_NAMES + NUMPY_DTYPE_TYPE_NAMES + CONTAINER_TYPE_NAMES
    ):
        module_name, _, type_name = full_name.rpartition(".")
        yield gettype(module_name=module_name, cls_or_func=type_name)


def _unsupported_estimators(type_filter=None):
    for name, Estimator in all_estimators(type_filter=type_filter):
        if Estimator not in UNSUPPORTED_TYPES:
            continue
        try:
            # suppress warnings here for skipped estimators.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=SkipTestWarning,
                    message="Can't instantiate estimator",
                )
                # Get the first instance directly from the generator
                estimators = construct_instances(Estimator)
                # with the kind of data we pass, it needs to be 1 for the few
                # estimators which have this.
                for estimator in estimators:
                    if "n_components" in estimator.get_params():
                        estimator.set_params(n_components=1)
                        # Then n_best needs to be <= n_components
                        if "n_best" in estimator.get_params():
                            estimator.set_params(n_best=1)
                    if "patch_size" in estimator.get_params():
                        # set patch size to fix PatchExtractor test.
                        estimator.set_params(patch_size=(3, 3))
        except SkipTest:
            continue

        yield estimator


@pytest.mark.parametrize(
    "estimator", list(_tested_estimators()), ids=_get_check_estimator_ids
)
def test_can_persist_non_fitted(estimator):
    """Check that non-fitted estimators can be persisted."""
    dumped = dumps(estimator)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(estimator.get_params(), loaded.get_params())


def get_input(estimator):
    # Return a valid input for estimator.fit

    # TODO: make this a parameter and test with sparse data
    # TODO: try with pandas.DataFrame as well
    if is_regressor(estimator):
        # classifier data can lead to failure of certain regressors to fit, e.g.
        # RANSAC in sklearn 0.24, so regression data is needed
        X, y = make_regression(
            n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
        )
    else:
        X, y = make_classification(
            n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
        )
    y = _enforce_estimator_tags_y(estimator, y)
    X = _enforce_estimator_tags_X(estimator, X)

    tags = get_tags(estimator)

    if tags.input_tags.pairwise:
        # return a square matrix of size N_FEATURES x N_FEATURES and positive values
        return np.abs(X[:N_FEATURES, :N_FEATURES]), y[:N_FEATURES]

    if tags.input_tags.positive_only:
        # Some models require positive X
        return np.abs(X), y

    if tags.input_tags.two_d_array:
        return X, y

    if tags.input_tags.one_d_array:
        if X.ndim == 1:
            return X, y
        return X[:, 0], y

    if tags.input_tags.three_d_array:
        return load_sample_images().images[1], None

    if tags.target_tags.one_d_labels:
        # model only expects y
        return y, None

    if tags.target_tags.two_d_labels:
        return [(1, 2), (3,)], None

    if tags.input_tags.categorical:
        X = [["Male", 1], ["Female", 3], ["Female", 2]]
        y = y[: len(X)] if tags.target_tags.required else None
        return X, y

    if tags.input_tags.dict:
        return [{"foo": 1, "bar": 2}, {"foo": 3, "baz": 1}], None

    if tags.input_tags.string:
        return [
            "This is the first document.",
            "This document is the second document.",
            "And this is the third one.",
            "Is this the first document?",
        ], None

    if tags.input_tags.sparse:
        # TfidfTransformer in sklearn 0.24 needs this
        return SPARSE_CONTAINER(X), y

    raise ValueError(f"Unsupported X type for estimator: {tags.input_tags}")


@pytest.mark.parametrize(
    "estimator", list(_tested_estimators()), ids=_get_check_estimator_ids
)
def test_can_persist_fitted(estimator):
    """Check that fitted estimators can be persisted and return the right results."""
    if type(estimator).__name__ == "SpectralEmbedding" and sklearn_forces_sparray():
        # Upstream scikit-learn bug: with ``sparse_interface="sparray"``,
        # SpectralEmbedding builds a sparse array with int64 indices which
        # scikit-learn's own ``_check_large_sparse`` then rejects. Reproducible
        # with plain scikit-learn (no skops). Remove once fixed upstream.
        pytest.xfail(
            "SpectralEmbedding + sparse_interface='sparray' produces int64-index "
            "sparse arrays rejected by sklearn's own validation (upstream bug)"
        )

    set_random_state(estimator, random_state=0)

    X, y = get_input(estimator)
    if get_tags(estimator).requires_fit:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module="sklearn")
            if y is not None:
                estimator.fit(X, y)
            else:
                estimator.fit(X)

    # test that we can get a list of untrusted types. This is a smoke test
    # to make sure there are no errors running this method.
    # it is in this test to save time, as it requires a fitted estimator.
    dumped = dumps(estimator)
    untrusted_types = get_untrusted_types(data=dumped)

    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(estimator.__dict__, loaded.__dict__)

    assert not any(type_ in SKLEARN_ESTIMATOR_TYPE_NAMES for type_ in untrusted_types)
    assert not any(type_ in SCIPY_UFUNC_TYPE_NAMES for type_ in untrusted_types)
    assert not any(type_ in NUMPY_UFUNC_TYPE_NAMES for type_ in untrusted_types)
    assert not any(type_ in NUMPY_DTYPE_TYPE_NAMES for type_ in untrusted_types)
    assert_method_outputs_equal(estimator, loaded, X)


@pytest.mark.parametrize(
    "ufunc",
    list(_tested_ufuncs()),
    ids=SCIPY_UFUNC_TYPE_NAMES + NUMPY_UFUNC_TYPE_NAMES,
)
def test_can_trust_ufuncs(ufunc):
    dumped = dumps(ufunc)
    untrusted_types = get_untrusted_types(data=dumped)
    assert len(untrusted_types) == 0


@pytest.mark.parametrize(
    "type_",
    list(_tested_types()),
    ids=PRIMITIVE_TYPE_NAMES + NUMPY_DTYPE_TYPE_NAMES + CONTAINER_TYPE_NAMES,
)
def test_can_trust_types(type_):
    dumped = dumps(type_)
    untrusted_types = get_untrusted_types(data=dumped)
    assert len(untrusted_types) == 0


@pytest.mark.skipif(
    parse_version(sklearn.__version__) < parse_version("1.4"),
    reason=(
        "Before scikit-learn 1.4, GradientBoosting uses different internal loss "
        "objects (sklearn.ensemble._gb_losses) that are not supported as trusted types."
    ),
)
@pytest.mark.parametrize(
    ("estimator", "problem_type"),
    [
        pytest.param(
            GradientBoostingClassifier(loss="log_loss", n_estimators=5),
            "multiclass",
            id="GradientBoostingClassifier-log_loss-multiclass",
        ),
        pytest.param(
            GradientBoostingClassifier(loss="exponential", n_estimators=5),
            "binary",
            id="GradientBoostingClassifier-exponential",
        ),
        pytest.param(
            GradientBoostingRegressor(loss="squared_error", n_estimators=5),
            "regression",
            id="GradientBoostingRegressor-squared_error",
        ),
        pytest.param(
            GradientBoostingRegressor(loss="absolute_error", n_estimators=5),
            "regression",
            id="GradientBoostingRegressor-absolute_error",
        ),
        pytest.param(
            GradientBoostingRegressor(loss="huber", n_estimators=5),
            "regression",
            id="GradientBoostingRegressor-huber",
        ),
        pytest.param(
            GradientBoostingRegressor(loss="quantile", n_estimators=5, alpha=0.8),
            "regression",
            id="GradientBoostingRegressor-quantile",
        ),
        pytest.param(
            HistGradientBoostingClassifier(loss="log_loss", max_iter=5),
            "binary",
            id="HistGradientBoostingClassifier-log_loss",
        ),
        pytest.param(
            HistGradientBoostingRegressor(loss="gamma", max_iter=5),
            "positive_regression",
            id="HistGradientBoostingRegressor-gamma",
        ),
        pytest.param(
            HistGradientBoostingRegressor(loss="poisson", max_iter=5),
            "positive_regression",
            id="HistGradientBoostingRegressor-poisson",
        ),
    ],
)
def test_gradient_boosting_estimators_trust_internals_except_tree_types(
    estimator, problem_type
):
    """Fitted GB/HGB models save and load with the non-public sklearn
    internals they rely on (loss functions, link functions, Cython loss
    classes, _BinMapper) trusted by default, but not their raw tree storage
    (``sklearn.tree._tree.Tree`` / ``TreePredictor``): loading their content is
    not validated, so a crafted file can crash the process at predict time.
    These remain loadable by explicitly trusting that one type, e.g.
    ``trusted=["sklearn.tree._tree.Tree"]``."""
    set_random_state(estimator, random_state=0)

    if problem_type == "binary":
        X, y = make_classification(
            n_samples=N_SAMPLES,
            n_features=N_FEATURES,
            n_classes=2,
            n_informative=5,
            random_state=0,
        )
    elif problem_type == "multiclass":
        # n_samples must be > n_classes * n_clusters_per_class to avoid errors
        X, y = make_classification(
            n_samples=140,
            n_features=N_FEATURES,
            n_classes=3,
            n_informative=8,
            n_clusters_per_class=1,
            random_state=0,
        )
    elif problem_type == "positive_regression":
        X, y = make_regression(
            n_samples=N_SAMPLES,
            n_features=N_FEATURES,
            random_state=0,
        )
        y = np.abs(y) + 1
    else:
        X, y = make_regression(
            n_samples=N_SAMPLES,
            n_features=N_FEATURES,
            random_state=0,
        )

    estimator.fit(X, y)

    dumped = dumps(estimator)

    # GB models embed their trees via sklearn.tree._tree.Tree, HGB models via
    # their own TreePredictor; neither is trusted by default.
    expected_type = (
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
        if type(estimator).__name__.startswith("HistGradientBoosting")
        else "sklearn.tree._tree.Tree"
    )
    assert get_untrusted_types(data=dumped) == [expected_type]

    with pytest.raises(UntrustedTypesFoundException, match=expected_type):
        loads(dumped)

    # Trust exactly (and only) the one type known to be needed here, rather
    # than blindly trusting everything `get_untrusted_types` reports.
    loaded = loads(dumped, trusted=[expected_type])
    assert_params_equal(estimator.__dict__, loaded.__dict__)
    assert_method_outputs_equal(estimator, loaded, X)


@pytest.mark.parametrize(
    ("estimator", "expected_type"),
    [
        (
            DecisionTreeClassifier(random_state=0),
            "sklearn.tree._tree.Tree",
        ),
        (
            HistGradientBoostingClassifier(max_iter=5, random_state=0),
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ),
    ],
)
def test_untrusted_tree_types_explain_the_risk(estimator, expected_type):
    """The error raised for these types should explain *why* they're not
    trusted, since loading them is otherwise indistinguishable from any other
    untrusted type."""
    X, y = make_classification(
        n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
    )
    estimator.fit(X, y)
    dumped = dumps(estimator)

    with pytest.raises(UntrustedTypesFoundException) as exc_info:
        loads(dumped)

    msg = str(exc_info.value)
    assert expected_type in msg
    assert "predict" in msg
    assert "segfault" in msg or "crash" in msg


def test_untrusted_estimator_names_have_reasons():
    """Every estimator removed from the default-trusted set must ship an
    explanation, so the error can tell the user why it is not trusted and how
    to load it anyway."""
    assert SKLEARN_UNTRUSTED_ESTIMATOR_TYPE_NAMES  # guard against an empty list
    for name in SKLEARN_UNTRUSTED_ESTIMATOR_TYPE_NAMES:
        assert name in UNTRUSTED_TYPE_REASONS


def test_libsvm_validation_version_gate():
    """The libsvm estimators are untrusted *until* a scikit-learn version
    validates their arrays at load time. With no such version yet
    (``validated_version=None``) they are untrusted on every version; setting a
    fixed version re-trusts them from that version on."""
    # No fixed version yet: never treated as validated, so always untrusted.
    assert _sklearn_validates_libsvm_load("1.9.0", None) is False
    assert _sklearn_validates_libsvm_load("999.0", None) is False
    # Once a fixed version is set, re-trust from that version on (inclusive).
    assert _sklearn_validates_libsvm_load("1.10.0", "1.11") is False
    assert _sklearn_validates_libsvm_load("1.11.0", "1.11") is True
    assert _sklearn_validates_libsvm_load("1.12.0", "1.11") is True
    # The shipped default keeps them untrusted on the installed scikit-learn.
    assert _SKLEARN_LIBSVM_VALIDATED_VERSION is None
    assert not _sklearn_validates_libsvm_load(
        sklearn.__version__, _SKLEARN_LIBSVM_VALIDATED_VERSION
    )


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(SVC(random_state=0), id="SVC"),
        pytest.param(NuSVC(random_state=0), id="NuSVC"),
        pytest.param(SVR(), id="SVR"),
        pytest.param(NuSVR(), id="NuSVR"),
        pytest.param(OneClassSVM(), id="OneClassSVM"),
    ],
)
def test_libsvm_estimators_not_trusted_by_default(estimator):
    """libsvm-backed SVMs are public estimators but are not trusted by default:
    they hand their saved arrays to libsvm's C code, which indexes into them
    without bounds checks, so a crafted file can crash the process at predict
    time (GHSA-qv59-26gx-cp7w). Unlike the tree types, the unsafe data lives on
    the estimator itself rather than in a separate internal type, so it is the
    estimator that is reported as untrusted. It remains loadable by explicitly
    trusting that type, e.g. ``trusted=["sklearn.svm._classes.SVC"]``."""
    X, y = make_classification(
        n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
    )
    if is_regressor(estimator):
        _, y = make_regression(
            n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
        )
    if isinstance(estimator, OneClassSVM):
        estimator.fit(X)
    else:
        estimator.fit(X, y)

    expected_type = f"sklearn.svm._classes.{type(estimator).__name__}"
    assert expected_type in SKLEARN_UNTRUSTED_ESTIMATOR_TYPE_NAMES
    assert expected_type in UNTRUSTED_TYPE_REASONS

    dumped = dumps(estimator)
    assert get_untrusted_types(data=dumped) == [expected_type]

    # Loading without trusting it is refused with a message that explains why.
    with pytest.raises(UntrustedTypesFoundException) as exc_info:
        loads(dumped)
    msg = str(exc_info.value)
    assert expected_type in msg
    assert "predict" in msg
    assert "segfault" in msg or "crash" in msg

    # Trust exactly (and only) the one type known to be needed here.
    loaded = loads(dumped, trusted=[expected_type])
    assert_params_equal(estimator.__dict__, loaded.__dict__)
    assert_method_outputs_equal(estimator, loaded, X)


@pytest.mark.parametrize(
    "estimator", list(_unsupported_estimators()), ids=_get_check_estimator_ids
)
def test_unsupported_type_raises(estimator):
    """Estimators that are known to fail should raise an error"""
    set_random_state(estimator, random_state=0)
    X, y = get_input(estimator)
    if get_tags(estimator).requires_fit:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module="sklearn")
            if y is not None:
                estimator.fit(X, y)
            else:
                estimator.fit(X)

    msg = f"Objects of type {estimator.__class__.__name__} are not supported yet"
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(estimator)


class RandomStateEstimator(BaseEstimator):
    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y, **fit_params):
        if isinstance(self.random_state, np.random.Generator):
            # forwards compatibility with np.random.Generator
            self.random_state_ = self.random_state
        else:
            self.random_state_ = check_random_state(self.random_state)
        return self


@pytest.mark.parametrize(
    "random_state",
    [
        None,
        0,
        np.random.RandomState(42),
        np.random.default_rng(),
        np.random.Generator(np.random.PCG64DXSM(seed=123)),
    ],
    ids=["None", "int", "RandomState", "default_rng", "Generator"],
)
def test_random_state(random_state):
    # Numpy random Generators
    # (https://numpy.org/doc/stable/reference/random/generator.html) are not
    # supported by sklearn yet but will be in the future, thus they're tested
    # here
    est = RandomStateEstimator(random_state=random_state).fit(None, None)
    est.random_state_.random(123)  # move RNG forwards

    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)

    if hasattr(est, "__dict__"):
        # what to do if object has no __dict__, like Generator?
        assert_params_equal(est.__dict__, loaded.__dict__)

    rand_floats_expected = est.random_state_.random(100)
    rand_floats_loaded = loaded.random_state_.random(100)
    np.testing.assert_equal(rand_floats_loaded, rand_floats_expected)


class CVEstimator(BaseEstimator):
    def __init__(self, cv=None):
        self.cv = cv

    def fit(self, X, y, **fit_params):
        self.cv_ = check_cv(self.cv)
        return self

    def split(self, X, **kwargs):
        return list(self.cv_.split(X, **kwargs))


@pytest.mark.parametrize(
    "cv",
    [
        None,
        3,
        KFold(4, shuffle=True, random_state=42),
        GroupKFold(5),
        ShuffleSplit(6, random_state=np.random.RandomState(123)),
    ],
)
def test_cross_validator(cv):
    est = CVEstimator(cv=cv).fit(None, None)
    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    X, y = make_classification(
        n_samples=N_SAMPLES, n_features=N_FEATURES, random_state=0
    )

    kwargs = {}
    name = est.cv_.__class__.__name__.lower()
    if "stratified" in name:
        kwargs["y"] = y
    if "group" in name:
        kwargs["groups"] = np.random.randint(0, 5, size=len(y))

    splits_est = est.split(X, **kwargs)
    splits_loaded = loaded.split(X, **kwargs)
    assert len(splits_est) == len(splits_loaded)
    for split_est, split_loaded in zip(splits_est, splits_loaded):
        np.testing.assert_equal(split_est, split_loaded)


class EstimatorWith2dObjectArray(BaseEstimator):
    def fit(self, X, y=None, **fit_params):
        self.obj_array_ = np.array([[1, "2"], [3.0, None]])
        return self


@pytest.mark.parametrize(
    "transpose",
    [
        False,
        pytest.param(True, marks=pytest.mark.xfail(raises=AssertionError)),
    ],
)
def test_numpy_object_dtype_2d_array(transpose):
    # Explicitly test multi-dimensional (i.e. more than 1) object arrays, since
    # those use json instead of numpy.save/load and some errors may only occur
    # with multi-dimensional arrays (e.g. mismatched contiguity). For
    # F-contiguous object arrays, this test currently fails, as the array is
    # loaded as C-contiguous.
    est = EstimatorWith2dObjectArray().fit(None)
    if transpose:
        est.obj_array_ = est.obj_array_.T

    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(est.__dict__, loaded.__dict__)


@pytest.mark.parametrize(
    "shape", [(0,), (0, 3), (2, 0), (2, 0, 3), (2, 3, 0), (0, 2, 3), (2, 3)]
)
@pytest.mark.parametrize("use_file", [False, True])
def test_numpy_object_dtype_empty_array(shape, use_file, tmp_path):
    arr = np.full(shape, "value", dtype=object)

    if use_file:
        path = tmp_path / "array.skops"
        dump(arr, path)
        loaded = load(path)
    else:
        loaded = loads(dumps(arr))

    assert loaded.shape == shape
    assert loaded.dtype == arr.dtype
    np.testing.assert_array_equal(loaded, arr)


@pytest.mark.parametrize("shape", [(2,), (2, 2), (2, 3, 2)])
@pytest.mark.parametrize(
    "cell",
    [[1, 2], (1, 2), np.array([1, 2])],
    ids=["list", "tuple", "ndarray"],
)
def test_numpy_object_dtype_sequence_cells(shape, cell):
    # Regression test for gh-561: cells of a multi-dimensional object array
    # which are sequences of equal length used to be expanded into extra axes
    # of the loaded array, changing both its shape and the type of its cells.
    arr = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        arr[index] = cell

    loaded = loads(dumps(arr))

    assert loaded.shape == shape
    assert loaded.dtype == arr.dtype
    for index in np.ndindex(shape):
        assert type(loaded[index]) is type(cell)
        np.testing.assert_array_equal(loaded[index], cell)


def test_metainfo():
    class MyEstimator(BaseEstimator):
        """Estimator with attributes of different supported types"""

        def fit(self, X, y=None, **fit_params):
            self.builtin_ = [1, 2, 3]
            self.stdlib_ = Counter([10, 20, 20, 30, 30, 30])
            self.numpy_ = np.arange(5)
            self.sparse_ = SPARSE_CONTAINER([[0, 1], [1, 0]])
            self.sklearn_ = LogisticRegression()
            # create a nested data structure to check if that works too
            self.nested_ = {
                "builtin_": self.builtin_,
                "stdlib_": self.stdlib_,
                "numpy_": self.numpy_,
                "sparse_": self.sparse_,
                "sklearn_": self.sklearn_,
            }
            return self

    # safe and load the schema
    estimator = MyEstimator().fit(None)
    dumped = dumps(estimator)
    schema = json.loads(ZipFile(io.BytesIO(dumped)).read("schema.json"))

    # check some schema metainfo
    assert schema["protocol"] == skops.io._protocol.PROTOCOL
    assert schema["_skops_version"] == skops.__version__

    # additionally, check following metainfo: class, module, and version
    expected = {
        "builtin_": {
            "__class__": "list",
            "__module__": "builtins",
        },
        "stdlib_": {
            "__class__": "Counter",
            "__module__": "collections",
        },
        "numpy_": {
            "__class__": "ndarray",
            "__module__": "numpy",
        },
        "sparse_": {
            "__class__": SPARSE_CONTAINER.__name__,
            "__module__": "scipy.sparse",
        },
        "sklearn_": {
            "__class__": "LogisticRegression",
            "__module__": "sklearn.linear_model",
        },
    }
    # check both the top level state and the nested state
    states = (
        schema["content"]["content"],
        schema["content"]["content"]["nested_"]["content"],
    )
    for key, val_expected in expected.items():
        for state in states:
            val_state = state[key]
            # check presence of "content"/"file" but not exact values
            assert ("content" in val_state) or ("file" in val_state)
            assert val_state["__class__"] == val_expected["__class__"]
            # We don't want to compare full module structures, because they can
            # change across versions, e.g. 'scipy.sparse.csr' moving to
            # 'scipy.sparse._csr'.
            assert val_state["__module__"].startswith(val_expected["__module__"])


class EstimatorIdenticalArrays(BaseEstimator):
    """Estimator that stores multiple references to the same array"""

    def fit(self, X, y=None, **fit_params):
        # each block below should reference the same file
        self.X = X
        self.X_2 = X
        self.X_list = [X, X]
        self.X_dict = {"a": X, 2: X}

        # copies are not deduplicated
        X_copy = X.copy()
        self.X_copy = X_copy
        self.X_copy2 = X_copy

        # transposed matrices are not the same
        X_T = X.T
        self.X_T = X_T
        self.X_T2 = X_T

        # slices are not the same
        self.vector = X[0]

        self.vector_2 = X[0]

        self.scalar = X[0, 0]

        self.scalar_2 = X[0, 0]

        # deduplication should work on sparse containers
        X_sparse = SPARSE_CONTAINER(X)
        self.X_sparse = X_sparse
        self.X_sparse2 = X_sparse

        return self


def test_identical_numpy_arrays_not_duplicated():
    # Test that identical numpy arrays are not stored multiple times
    X = np.random.random((10, 5))
    estimator = EstimatorIdenticalArrays().fit(X)
    dumped = dumps(estimator)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(estimator.__dict__, loaded.__dict__)

    # check number of numpy arrays stored on disk
    with ZipFile(io.BytesIO(dumped), "r") as input_zip:
        files = input_zip.namelist()
    # expected number of files are:
    # schema, X, X_copy, X_t, 2 vectors, 2 scalars, X_sparse = 9
    expected_files = 9
    num_files = len(files)
    assert num_files == expected_files


class NumpyDtypeObjectEstimator(BaseEstimator):
    """An estimator with a numpy array of dtype object"""

    def fit(self, X, y=None, **fit_params):
        self.obj_ = np.zeros(3, dtype=object)
        return self


def test_numpy_dtype_object_does_not_store_broken_file():
    # This addresses a specific bug where trying to store an object numpy array
    # resulted in the creation of a broken .npy file being left over. This is
    # because numpy tries to write to the file until it encounters an error and
    # raises, but then doesn't clean up said file. Before the bugfix in #150, we
    # would include that broken file in the zip archive, although we wouldn't do
    # anything with it. Here we test that no such file exists.
    estimator = NumpyDtypeObjectEstimator().fit(None)
    dumped = dumps(estimator)
    with ZipFile(io.BytesIO(dumped), "r") as input_zip:
        files = input_zip.namelist()

    # this estimator should not have any numpy file
    assert not any(file.endswith(".npy") for file in files)


def test_loads_from_str():
    # loads expects bytes, not str
    msg = "Can't load skops format from string, pass bytes"
    with pytest.raises(TypeError, match=msg):
        loads("this is a string")  # pyrefly: ignore[bad-argument-type]


def test_get_tree_unknown_type_error_msg():
    state = get_state(("hi", [123]), make_save_context())
    state["__loader__"] = "this_get_tree_does_not_exist"
    msg = "Can't find loader this_get_tree_does_not_exist for type builtins.tuple."
    with pytest.raises(TypeError, match=msg):
        get_tree(state, make_load_context(), trusted=None)


def _set_protocol(data: bytes, protocol: object) -> bytes:
    """Return a copy of a skops dump with the protocol in schema.json replaced."""
    out = io.BytesIO()
    with ZipFile(io.BytesIO(data), "r") as src, ZipFile(out, "w") as dst:
        for name in src.namelist():
            content = src.read(name)
            if name == "schema.json":
                schema = json.loads(content)
                schema["protocol"] = protocol
                content = json.dumps(schema).encode()
            dst.writestr(name, content)
    return out.getvalue()


@pytest.mark.parametrize(
    "protocol, err",
    [
        (PROTOCOL + 1, ValueError),
        (-1, ValueError),
        ("0", TypeError),
        (1.0, TypeError),
        # bool is an int subclass; True would otherwise be treated as protocol 1
        (True, TypeError),
        (None, TypeError),
    ],
)
def test_invalid_protocol_is_rejected(protocol, err, tmp_path):
    # The protocol in schema.json selects which Node classes audit and construct
    # the file, so every entry point must validate it before building the tree.
    data = _set_protocol(dumps(LogisticRegression()), protocol)
    path = tmp_path / "model.skops"
    path.write_bytes(data)

    with pytest.raises(err, match="protocol"):
        loads(data, trusted=[])
    with pytest.raises(err, match="protocol"):
        load(path, trusted=[])
    with pytest.raises(err, match="protocol"):
        get_untrusted_types(data=data)
    with pytest.raises(err, match="protocol"):
        visualize(data)


def test_newer_protocol_error_suggests_updating_skops():
    data = _set_protocol(dumps(LogisticRegression()), PROTOCOL + 1)
    with pytest.raises(ValueError, match="update skops"):
        loads(data, trusted=[])


class _BoundMethodHolder:
    """Used to test the ability to serialize and deserialize bound methods"""

    def __init__(self, object_state: str):
        # Initialize with some state to make sure state is persisted
        self.object_state = object_state
        # bind some method to this object, could be any persistable function
        self.chosen_function = np.log

    def bound_method(self, x):
        return self.chosen_function(x)

    def other_bound_method(self, x):
        # arbitrary other function, used for checking single instance loaded
        return self.chosen_function(x)


class TestPersistingBoundMethods:
    @staticmethod
    def assert_transformer_persisted_correctly(
        loaded_transformer: FunctionTransformer,
        original_transformer: FunctionTransformer,
    ):
        """Checks that a persisted and original transformer are equivalent, including
        the func passed to it
        """
        assert loaded_transformer.func.__name__ == original_transformer.func.__name__

        assert_params_equal(
            loaded_transformer.func.__self__.__dict__,
            original_transformer.func.__self__.__dict__,
        )
        assert_params_equal(loaded_transformer.__dict__, original_transformer.__dict__)

    @staticmethod
    def assert_bound_method_holder_persisted_correctly(
        original_obj: _BoundMethodHolder, loaded_obj: _BoundMethodHolder
    ):
        """Checks that the persisted and original instances of _BoundMethodHolder are
        equivalent
        """
        assert original_obj.bound_method.__name__ == loaded_obj.bound_method.__name__
        assert original_obj.chosen_function == loaded_obj.chosen_function

        assert_params_equal(original_obj.__dict__, loaded_obj.__dict__)

    def test_for_base_case_returns_as_expected(self):
        initial_state = "This is an arbitrary state"
        obj = _BoundMethodHolder(object_state=initial_state)
        bound_function = obj.bound_method
        transformer = FunctionTransformer(func=bound_function)

        dumped = dumps(transformer)
        untrusted_types = get_untrusted_types(data=dumped)
        loaded_transformer = loads(dumped, trusted=untrusted_types)
        loaded_obj = loaded_transformer.func.__self__

        self.assert_transformer_persisted_correctly(loaded_transformer, transformer)
        self.assert_bound_method_holder_persisted_correctly(obj, loaded_obj)

    def test_when_object_is_changed_after_init_works_as_expected(self):
        # given change to object with bound method after initialisation,
        # make sure still persists correctly

        initial_state = "This is an arbitrary state"
        obj = _BoundMethodHolder(object_state=initial_state)
        obj.chosen_function = np.sqrt
        bound_function = obj.bound_method

        transformer = FunctionTransformer(func=bound_function)

        dumped = dumps(transformer)
        untrusted_types = get_untrusted_types(data=dumped)
        loaded_transformer = loads(dumped, trusted=untrusted_types)
        loaded_obj = loaded_transformer.func.__self__

        self.assert_transformer_persisted_correctly(loaded_transformer, transformer)
        self.assert_bound_method_holder_persisted_correctly(obj, loaded_obj)

    def test_works_when_given_multiple_bound_methods_attached_to_single_instance(self):
        obj = _BoundMethodHolder(object_state="")

        transformer = FunctionTransformer(
            func=obj.bound_method, inverse_func=obj.other_bound_method
        )

        dumped = dumps(transformer)
        untrusted_types = get_untrusted_types(data=dumped)
        loaded_transformer = loads(dumped, trusted=untrusted_types)

        # check that both func and inverse_func are from the same object instance
        loaded_0 = loaded_transformer.func.__self__
        loaded_1 = loaded_transformer.inverse_func.__self__
        assert loaded_0 is loaded_1

    def test_scipy_stats(self):
        # Regression test for gh-184: scipy's discrete distributions keep a
        # numpy.vectorize of one of their own bound methods as an attribute,
        # which is a reference back to the distribution.
        estimator = FunctionTransformer(func=stats.zipf)
        dumped = dumps(estimator)
        untrusted_types = get_untrusted_types(data=dumped)
        loaded = loads(dumped, trusted=untrusted_types)
        assert type(loaded.func) is type(stats.zipf)
        assert loaded.func.pmf(2, 3) == pytest.approx(stats.zipf.pmf(2, 3))


class CustomEstimator(BaseEstimator):
    """Estimator with np array, np scalar, and sparse container attribute"""

    def fit(self, X, y=None):
        self.numpy_array = np.zeros(3)
        self.numpy_scalar = np.ones(1)[0]
        # 2D input: sparse *arrays* (unlike matrices) don't accept 1D on all
        # supported scipy versions.
        self.sparse_matrix = SPARSE_CONTAINER(np.arange(3).reshape(1, -1))
        return self


def test_dump_to_and_load_from_disk(tmp_path):
    # Test saving to and loading from disk. Functionality-wise, this is almost
    # identical to saving to and loading from memory using dumps and loads.
    # Therefore, only test functionality that is specific to dump and load.

    estimator = CustomEstimator().fit(None)
    f_name = tmp_path / "estimator.skops"
    dump(estimator, f_name)
    file = Path(f_name)
    assert file.exists()

    with ZipFile(f_name, "r") as input_zip:
        files = input_zip.namelist()

    # there should be 4 files total, schema.json, 2 np arrays, 1 sparse container
    assert len(files) == 4
    assert "schema.json" in files

    num_array_files = sum(1 for file in files if file.endswith(".npy"))
    assert num_array_files == 2
    num_sparse_files = sum(1 for file in files if file.endswith(".npz"))
    assert num_sparse_files == 1

    # check that schema is valid json by loading it
    json.loads(ZipFile(f_name).read("schema.json"))

    # load and compare the actual estimator
    loaded = load(f_name, trusted=get_untrusted_types(file=f_name))
    assert_params_equal(loaded.__dict__, estimator.__dict__)


def test_disk_and_memory_are_identical(tmp_path):
    # Test that model hashes are the same for models stored on disk and in
    # memory.
    # Use a somewhat complex model.
    # fmt: off
    estimator = Pipeline([
        ("features", FeatureUnion([
            ("scaler", StandardScaler()),
            ("scaled-poly", Pipeline([
                ("polys", FeatureUnion([
                    ("poly1", PolynomialFeatures()),
                    ("poly2", PolynomialFeatures(degree=3, include_bias=False))
                ])),
                ("square-root", FunctionTransformer(np.sqrt)),
                ("scale", MinMaxScaler()),
            ])),
        ])),
        ("clf", LogisticRegression(random_state=0, solver="saga")),
    ]).fit([[0, 1], [2, 3], [4, 5]], [0, 1, 2])
    # fmt: on

    f_name = tmp_path / "estimator.skops"
    dump(estimator, f_name)
    loaded_disk = load(f_name, trusted=get_untrusted_types(file=f_name))
    loaded_memory = loads(
        dumps(estimator), trusted=get_untrusted_types(data=dumps(estimator))
    )

    assert joblib.hash(loaded_disk) == joblib.hash(loaded_memory)


def test_dump_and_load_with_file_wrapper(tmp_path):
    # The idea here is to make it possible to use dump and load with a file
    # wrapper, i.e. using 'with open(...)'. This makes it easier to search and
    # replace pickle dump and load by skops dump and load.
    estimator = LogisticRegression().fit([[0, 1], [2, 3], [4, 5]], [0, 1, 1])
    f_name = tmp_path / "estimator.skops"

    with open(f_name, "wb") as f:
        dump(estimator, f)
    with open(f_name, "rb") as f:
        loaded = load(f, trusted=get_untrusted_types(file=f_name))

    assert_params_equal(loaded.__dict__, estimator.__dict__)


@pytest.mark.parametrize(
    "obj",
    [
        np.array([1, 2]),
        [1, 2, 3],
        {1: 1, 2: 2},
        {1, 2, 3},
        "A string",
        np.random.RandomState(42),
    ],
)
def test_when_given_object_referenced_twice_loads_as_one_object(obj):
    an_object = {"obj_1": obj, "obj_2": obj}
    dumped = dumps(an_object)
    untrusted_types = get_untrusted_types(data=dumped)
    persisted_object = loads(dumped, trusted=untrusted_types)

    assert persisted_object["obj_1"] is persisted_object["obj_2"]


class EstimatorWithBytes(BaseEstimator):
    def fit(self, X, y, **fit_params):
        self.bytes_ = b"hello"
        self.bytearray_ = bytearray([0, 1, 2, 253, 254, 255])
        return self


def test_estimator_with_bytes():
    est = EstimatorWithBytes().fit(None, None)
    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(est.__dict__, loaded.__dict__)


def test_estimator_with_bytes_files_created(tmp_path):
    est = EstimatorWithBytes().fit(None, None)
    f_name = tmp_path / "estimator.skops"
    dump(est, f_name)
    file = Path(f_name)
    assert file.exists()

    with ZipFile(f_name, "r") as input_zip:
        files = input_zip.namelist()
    bin_files = [file for file in files if file.endswith(".bin")]
    assert len(bin_files) == 2


OPERATORS = [
    ("add", partial(operator.add, 0)),
    ("sub", partial(operator.sub, 0)),
    ("mul", partial(operator.mul, 1)),
    ("truediv", partial(operator.truediv, 1)),
    ("pow", partial(operator.pow, 1)),
    ("matmul", partial(operator.matmul, np.eye(N_SAMPLES))),
    ("iadd", partial(operator.iadd, 1)),
    ("isub", partial(operator.isub, 1)),
    ("imul", partial(operator.imul, 1)),
    ("itruediv", partial(operator.itruediv, 1)),
    ("ipow", partial(operator.ipow, 1)),
    # note: inplace matmul is not supported by numpy
    ("ge", partial(operator.ge, 0)),
    ("gt", partial(operator.gt, 0)),
    ("le", partial(operator.le, 0)),
    ("lt", partial(operator.lt, 0)),
    ("eq", partial(operator.eq, 0)),
    ("neg", operator.neg),
    ("attrgetter", operator.attrgetter("real")),
    ("attrgetter", operator.attrgetter("real", "real")),
    ("itemgetter", operator.itemgetter(None)),
    ("itemgetter", operator.itemgetter(None, None)),
    ("methodcaller", operator.methodcaller("round")),
    ("methodcaller", operator.methodcaller("round", 2)),
    ("methodcaller", operator.methodcaller("round", decimals=2)),
    ("methodcaller", operator.methodcaller("clip", 0, max=1)),
]

if sys.version_info >= (3, 11):
    OPERATORS.append(("call", partial(operator.call, len)))


@pytest.mark.parametrize("op", OPERATORS)
def test_persist_operator(op):
    # Test a couple of functions from the operator module. This is not an
    # exhaustive list but rather the most plausible functions. To check all
    # operators would require specific tests, not a generic one like this.
    # Fixes #283

    _, func = op
    # unfitted
    est = FunctionTransformer(func)
    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(est.__dict__, loaded.__dict__)

    # fitted
    X, y = get_input(est)
    est.fit(X, y)
    dumped = dumps(est)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)
    assert_params_equal(est.__dict__, loaded.__dict__)

    # Technically, we don't need to call transform. However, if this is skipped,
    # there is a danger to not define the function sufficiently, which could
    # lead to the test passing but being useless in practice -- e.g. for
    # func=operator.methodcaller, the test would pass without the fix for #283
    # but it would be useless in practice, since methodcaller is not properly
    # instantiated.
    est.transform(X)


@pytest.mark.parametrize(
    "func",
    [
        operator.methodcaller("upper"),
        operator.methodcaller("replace", "a", "b"),
        operator.methodcaller("split", "a", maxsplit=1),
        operator.methodcaller("split", maxsplit=1),
    ],
    ids=["no-args", "args", "args-and-kwargs", "kwargs"],
)
def test_persist_methodcaller(func):
    # methodcaller with keyword arguments reduces to a partial that holds the
    # method name and the keyword arguments; they used to be dropped when
    # saving, so the file could not be loaded.
    dumped = dumps(func)
    assert get_untrusted_types(data=dumped) == ["operator.methodcaller"]
    loaded = loads(dumped, trusted=["operator.methodcaller"])
    assert type(loaded) is operator.methodcaller
    assert loaded("a b a") == func("a b a")


@pytest.mark.parametrize("op", OPERATORS)
def test_persist_operator_raises_untrusted(op):
    # check that operators are not trusted by default, because at least some of
    # them could perform unsafe operations
    name, func = op
    est = FunctionTransformer(func)
    with pytest.raises(UntrustedTypesFoundException, match=name):
        loads(dumps(est), trusted=None)


def dummy_func(X):
    return X


@pytest.mark.parametrize("func", [np.sqrt, len, special.exp10, dummy_func])
def test_persist_function(func):
    estimator = FunctionTransformer(func=func)
    X, y = [0, 1], [2, 3]
    estimator.fit(X, y)

    dumped = dumps(estimator)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)

    # check that loaded estimator is identical
    assert_params_equal(estimator.__dict__, loaded.__dict__)
    assert_method_outputs_equal(estimator, loaded, X)


def test_compression_level():
    # Test that setting the compression to zlib and specifying a
    # compressionlevel reduces the dumped size.
    model = TfidfVectorizer().fit([np.__doc__])
    dumped_raw = dumps(model)
    dumped_compressed = dumps(model, compression=ZIP_DEFLATED, compresslevel=9)
    # This reduces the size substantially
    assert len(dumped_raw) > 5 * len(dumped_compressed)


@pytest.mark.parametrize("call_has_canonical_format", [False, True])
def test_sparse_matrix(call_has_canonical_format):
    # see https://github.com/skops-dev/skops/pull/375

    # note: this behavior is already implicitly tested by sklearn estimators
    # that use sparse matrices under the hood (tfidf) but it is better to check
    # the behavior explicitly. We deliberately exercise the legacy sparse
    # *matrix* type here, so silence scipy 2.0's spmatrix deprecation, which is
    # also emitted when the matrix is reconstructed on load.
    with suppress_spmatrix_deprecation():
        x = sparse.csr_matrix((3, 4))
        if call_has_canonical_format:
            x.has_canonical_format

        dumped = dumps(x)
        # sparse matrices are trusted by default
        assert get_untrusted_types(data=dumped) == []
        y = loads(dumped)

        assert_params_equal(x.__dict__, y.__dict__)


@pytest.mark.parametrize("call_has_canonical_format", [False, True])
def test_sparse_array(call_has_canonical_format):
    # scipy sparse *arrays* (the modern, NumPy-compatible replacement for sparse
    # matrices) should round-trip through the same efficient npz node.
    sparray_type = get_sparray_type()
    if sparray_type is None:
        pytest.skip("scipy sparse arrays are not available")

    x = sparse.csr_array((3, 4))
    if call_has_canonical_format:
        x.has_canonical_format

    dumped = dumps(x)
    # it should be stored as a single npz file, not decomposed as a plain object
    with ZipFile(io.BytesIO(dumped), "r") as input_zip:
        assert sum(1 for f in input_zip.namelist() if f.endswith(".npz")) == 1

    # sparse arrays are trusted by default
    assert get_untrusted_types(data=dumped) == []
    y = loads(dumped)

    assert isinstance(y, sparray_type)
    assert_params_equal(x.__dict__, y.__dict__)


SPARSE_FORMATS = ["csr", "csc", "bsr", "coo", "dia"]
# Every sparse class skops can load from an npz file.
SPARSE_TYPES = [
    getattr(sparse, f"{fmt}_{kind}")
    for kind in ["matrix", "array"]
    for fmt in SPARSE_FORMATS
    if hasattr(sparse, f"{fmt}_{kind}")
]


def _make_sparse(sparse_type):
    # constructing a sparse *matrix* warns on scipy 2.0; the matrix is deliberate
    with suppress_spmatrix_deprecation():
        return sparse_type(np.arange(16.0).reshape(4, 4))


def _rewrite_zip(data: bytes, rewrite) -> bytes:
    """Apply ``rewrite(files)`` to the ``{name: bytes}`` contents of a skops file."""
    with ZipFile(io.BytesIO(data)) as src:
        files = {name: src.read(name) for name in src.namelist()}
    rewrite(files)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name, content in files.items():
            out.writestr(name, content)
    return buffer.getvalue()


def _rewrite_sparse_npz(data: bytes, rewrite) -> bytes:
    """Apply ``rewrite(arrays)`` to the ``{name: array}`` npz of a sparse dump."""

    def rewrite_files(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        with np.load(io.BytesIO(files[name]), allow_pickle=False) as loaded:
            arrays = dict(loaded)
        rewrite(arrays)
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        files[name] = buffer.getvalue()

    return _rewrite_zip(data, rewrite_files)


def _sparse_dump_with_declared_type(module, class_name, x=None) -> bytes:
    """Dump ``x``, a csr sparse array by default, then rewrite the declared type
    in its schema."""

    def rewrite(files):
        schema = json.loads(files["schema.json"])
        schema["__module__"] = module
        schema["__class__"] = class_name
        files["schema.json"] = json.dumps(schema).encode()

    if x is None:
        x = sparse.csr_array(np.eye(2))
    return _rewrite_zip(dumps(x), rewrite)


@pytest.mark.parametrize("sparse_type", SPARSE_TYPES, ids=lambda t: t.__name__)
def test_sparse_trusted_by_default(sparse_type):
    # Also covers scipy 1.10, which has sparse arrays but no ``sparray``.
    x = _make_sparse(sparse_type)
    dumped = dumps(x)
    assert get_untrusted_types(data=dumped) == []
    # e.g. ``bsr_matrix.toarray`` builds a ``coo_matrix``, which warns on 2.0
    with suppress_spmatrix_deprecation():
        y = loads(dumped)
        np.testing.assert_array_equal(y.toarray(), x.toarray())
    assert type(y) is sparse_type


@pytest.mark.parametrize("fmt", SPARSE_FORMATS)
def test_sparse_array_stored_without_is_array(fmt):
    # scipy 1.10 writes no ``_is_array`` entry; such a file still loads as the
    # declared array.
    x = getattr(sparse, f"{fmt}_array")(np.arange(16.0).reshape(4, 4))
    dumped = _rewrite_sparse_npz(dumps(x), lambda arrays: arrays.pop("_is_array", None))
    with ZipFile(io.BytesIO(dumped)) as input_zip:
        (npz,) = [f for f in input_zip.namelist() if f.endswith(".npz")]
        with np.load(io.BytesIO(input_zip.read(npz))) as loaded:
            assert "_is_array" not in loaded.files

    # on scipy 2.0, ``load_npz`` building the intermediate matrix warns
    with suppress_spmatrix_deprecation():
        y = loads(dumped)
    assert type(y) is type(x)
    np.testing.assert_array_equal(y.toarray(), x.toarray())


def test_sparse_matrix_declared_but_array_stored_is_rejected():
    # A matrix is never stored with ``_is_array``.
    x = _make_sparse(sparse.csr_matrix)
    dumped = _rewrite_sparse_npz(
        dumps(x), lambda arrays: arrays.update(_is_array=np.array(True))
    )
    with pytest.raises(
        ValueError,
        match="Expected a stored sparse matrix of type csr_matrix, got csr_array",
    ):
        loads(dumped)


@pytest.mark.parametrize("fmt", SPARSE_FORMATS)
@pytest.mark.parametrize(
    "module, kind",
    [
        # where scipy 1.10 keeps the sparse arrays
        ("scipy.sparse._arrays", "array"),
        # where scipy 1.11 and later keep them
        ("scipy.sparse._{fmt}", "array"),
        # where scipy 1.8 and later keep the sparse matrices
        ("scipy.sparse._{fmt}", "matrix"),
        # where scipy before 1.8 kept the sparse matrices
        ("scipy.sparse.{fmt}", "matrix"),
    ],
)
def test_sparse_declared_module_of_any_scipy_version_loads(fmt, module, kind):
    # The module of a sparse class has moved between scipy versions; all are
    # accepted.
    sparse_type = getattr(sparse, f"{fmt}_{kind}")
    x = _make_sparse(sparse_type)
    data = _sparse_dump_with_declared_type(
        module.format(fmt=fmt), sparse_type.__name__, x
    )
    assert get_untrusted_types(data=data) == []
    with suppress_spmatrix_deprecation():
        y = loads(data)
        np.testing.assert_array_equal(y.toarray(), x.toarray())
    assert type(y) is sparse_type


@pytest.mark.parametrize(
    "module, class_name",
    [
        # the abstract bases, which genuine files never declare
        ("scipy.sparse._matrix", "spmatrix"),
        ("scipy.sparse._base", "sparray"),
        ("scipy.sparse._compressed", "_cs_matrix"),
        # other scipy.sparse types load_npz cannot build
        ("scipy.sparse._lil", "lil_matrix"),
        ("scipy.sparse.linalg", "LinearOperator"),
        # a loadable class name under a module it never lived in
        ("scipy.sparse.nonexistent", "csr_array"),
        ("builtins", "csr_matrix"),
    ],
)
def test_sparse_matrix_unsupported_declaration_is_rejected(module, class_name):
    # Only a type ``load_npz`` can build may be declared.
    data = _sparse_dump_with_declared_type(module, class_name)
    msg = "Expected a scipy.sparse type that can be loaded from an npz file"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=[f"{module}.{class_name}"])


@pytest.mark.parametrize(
    "module, class_name",
    [(None, "csr_array"), ("scipy.sparse._csr", 1), (["scipy"], "csr_array")],
)
def test_sparse_matrix_non_str_declaration_is_rejected(module, class_name):
    data = _sparse_dump_with_declared_type(module, class_name)
    msg = "Expected the type of a sparse matrix to be given as strings"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)


def test_sparse_matrix_non_scipy_declaration_is_rejected():
    # Refused even when the declared type is trusted.
    data = _sparse_dump_with_declared_type(
        "sklearn.linear_model._logistic", "LogisticRegression"
    )
    msg = "Expected a scipy.sparse type that can be loaded from an npz file"
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=["sklearn.linear_model._logistic.LogisticRegression"])


def test_sparse_matrix_stored_format_must_match_declared():
    # The file declares a csc_array but the npz holds a csr_array.
    data = _sparse_dump_with_declared_type("scipy.sparse._csc", "csc_array")
    msg = "Expected a stored sparse matrix of type csc_array, got csr_"
    with pytest.raises(ValueError, match=msg):
        loads(data)
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=["scipy.sparse._csc.csc_array"])


def _rewrite_sparse_schema(data: bytes, **changes) -> bytes:
    def rewrite(files):
        schema = json.loads(files["schema.json"])
        schema.update(changes)
        files["schema.json"] = json.dumps(schema).encode()

    return _rewrite_zip(data, rewrite)


def test_sparse_matrix_non_scipy_storage_type_is_rejected():
    data = _rewrite_sparse_schema(dumps(sparse.csr_array(np.eye(2))), type="other")
    with pytest.raises(TypeError, match="Cannot load object of type scipy.sparse"):
        loads(data)


def test_sparse_matrix_non_str_file_name_is_rejected():
    data = _rewrite_sparse_schema(dumps(sparse.csr_array(np.eye(2))), file=["a.npz"])
    with pytest.raises(ValueError, match=r"Expected a file name, got \['a.npz'\]"):
        loads(data)


def _sparse_dump_with_npy_version(version, magic=None) -> bytes:
    """Dump a csr array with every npz member written in npy ``version``, then
    optionally overwrite the members' magic version bytes."""

    def rewrite_files(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        with np.load(io.BytesIO(files[name]), allow_pickle=False) as loaded:
            arrays = dict(loaded)
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as npz:
            for key, value in arrays.items():
                member = io.BytesIO()
                np.lib.format.write_array(member, value, version=version)
                content = member.getvalue()
                if magic is not None:
                    content = content[:6] + bytes(magic) + content[8:]
                npz.writestr(f"{key}.npy", content)
        files[name] = buffer.getvalue()

    return _rewrite_zip(dumps(sparse.csr_array(np.eye(2))), rewrite_files)


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_sparse_matrix_npy_versions_load(version):
    y = loads(_sparse_dump_with_npy_version(version))
    assert type(y) is sparse.csr_array
    np.testing.assert_array_equal(y.toarray(), np.eye(2))


def test_sparse_matrix_unsupported_npy_version_is_rejected():
    data = _sparse_dump_with_npy_version((1, 0), magic=(4, 0))
    with pytest.raises(ValueError, match=r"unsupported npy version \(4, 0\)"):
        loads(data)


def test_sparse_matrix_built_type_must_match_declared(monkeypatch):
    # Safety net: ``_check_npz`` already prevents this for real files.
    import skops.io._scipy

    monkeypatch.setattr(
        skops.io._scipy, "load_npz", lambda _: sparse.csc_array(np.eye(2))
    )
    msg = r"Expected object of type scipy\.sparse\..*csr_array, got .*csc_array"
    with pytest.raises(ValueError, match=msg):
        loads(dumps(sparse.csr_array(np.eye(2))))


def _corrupt_indices(arrays):
    arrays["indices"] = arrays["indices"] + 10_000_000


def _corrupt_indptr(arrays):
    indptr = arrays["indptr"].copy()
    indptr[1], indptr[2] = indptr[2] + 1, indptr[1]
    arrays["indptr"] = indptr


@pytest.mark.parametrize("corrupt", [_corrupt_indices, _corrupt_indptr])
@pytest.mark.parametrize(
    "sparse_type",
    [t for t in SPARSE_TYPES if t.__name__.split("_")[0] in ("csr", "csc", "bsr")],
    ids=lambda t: t.__name__,
)
def test_sparse_matrix_crafted_index_arrays_are_rejected(sparse_type, corrupt):
    # Out-of-bounds index arrays are refused on load.
    x = _make_sparse(sparse_type)
    if sparse_type.__name__.startswith("bsr"):
        with suppress_spmatrix_deprecation():
            x = sparse_type(x.toarray(), blocksize=(2, 2))
    dumped = _rewrite_sparse_npz(dumps(x), corrupt)
    assert get_untrusted_types(data=dumped) == []
    with suppress_spmatrix_deprecation():
        with pytest.raises(ValueError, match=f"Invalid {sparse_type.__name__} struct"):
            loads(dumped)


@pytest.mark.parametrize(
    "sparse_type",
    [t for t in SPARSE_TYPES if t.__name__.startswith("coo")],
    ids=lambda t: t.__name__,
)
@pytest.mark.parametrize("delta", [10_000_000, -10_000_000])
def test_sparse_coo_crafted_index_arrays_are_rejected(sparse_type, delta):
    # the coo constructor checks its indices against the shape
    x = _make_sparse(sparse_type)

    def corrupt(arrays):
        arrays["row"] = arrays["row"] + delta

    dumped = _rewrite_sparse_npz(dumps(x), corrupt)
    with suppress_spmatrix_deprecation():
        with pytest.raises(ValueError, match=f"Invalid {sparse_type.__name__} struct"):
            loads(dumped)


@pytest.mark.parametrize(
    "sparse_type",
    [t for t in SPARSE_TYPES if t.__name__.startswith("dia")],
    ids=lambda t: t.__name__,
)
@pytest.mark.parametrize("offset", [4, -4, 2**31 - 1, -(2**31), 2**40])
def test_sparse_dia_offsets_out_of_range_are_rejected(sparse_type, offset):
    # A 4x4 matrix only has offsets -3 to 3.
    x = _make_sparse(sparse_type)

    def corrupt(arrays):
        offsets = arrays["offsets"].astype(np.int64)
        offsets[-1] = offset
        arrays["offsets"] = offsets

    dumped = _rewrite_sparse_npz(dumps(x), corrupt)
    assert get_untrusted_types(data=dumped) == []
    with suppress_spmatrix_deprecation():
        with pytest.raises(ValueError, match=f"Invalid {sparse_type.__name__} struct"):
            loads(dumped)


@pytest.mark.parametrize(
    "sparse_type",
    [t for t in SPARSE_TYPES if t.__name__.startswith("dia")],
    ids=lambda t: t.__name__,
)
def test_sparse_dia_shape_overflowing_offsets_dtype_is_rejected(sparse_type):
    # with int32 offsets, n_rows + n_cols overflows the offsets' dtype
    x = _make_sparse(sparse_type)

    def corrupt(arrays):
        arrays["shape"] = np.array([2**31 - 1, 4])

    dumped = _rewrite_sparse_npz(dumps(x), corrupt)
    with suppress_spmatrix_deprecation():
        with pytest.raises(ValueError, match=f"Invalid {sparse_type.__name__} struct"):
            loads(dumped)


def _npy_with_declared_shape(shape) -> bytes:
    """An npy member whose header declares ``shape`` but holds a single float."""
    buffer = io.BytesIO()
    header = {"descr": "<f8", "fortran_order": False, "shape": shape}
    np.lib.format.write_array_header_1_0(buffer, header)
    buffer.write(np.zeros(1).tobytes())
    return buffer.getvalue()


@pytest.mark.parametrize("member", ["format.npy", "data.npy"])
def test_sparse_npz_member_declaring_more_than_it_holds_is_rejected(member):
    # numpy allocates what an npy header declares before reading the data
    def rewrite(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        buffer = io.BytesIO()
        with ZipFile(io.BytesIO(files[name])) as src, ZipFile(buffer, "w") as out:
            for item in src.namelist():
                content = src.read(item)
                if item == member:
                    content = _npy_with_declared_shape((2**40,))
                out.writestr(item, content)
        files[name] = buffer.getvalue()

    dumped = _rewrite_zip(dumps(sparse.csr_array(np.eye(2))), rewrite)
    with pytest.raises(ValueError, match=f"{member} declares 8796093022208 bytes"):
        loads(dumped)


@pytest.mark.parametrize(
    "content",
    [b"", b"PK\x03\x04garbage", _npy_with_declared_shape((1,))],
    ids=["empty", "bad-zip", "bare-npy"],
)
def test_sparse_malformed_npz_is_rejected(content):
    def rewrite(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        files[name] = content

    dumped = _rewrite_zip(dumps(sparse.csr_array(np.eye(2))), rewrite)
    with pytest.raises(ValueError, match="corrupted or a malicious file"):
        loads(dumped)


# NumPy adds the sizes of these fields up in a C int: 4 GiB, which is 0
FOUR_GIB = ",".join(["(1073741824,)u1"] * 4)


def _npy_without_items(descr, shape) -> bytes:
    """An npy member of the given dtype and shape, which holds no items."""
    buffer = io.BytesIO()
    header = {"descr": descr, "fortran_order": False, "shape": shape}
    np.lib.format.write_array_header_1_0(buffer, header)
    return buffer.getvalue()


def _npy_3_0(header: bytes) -> bytes:
    """An npy member of version 3.0 with the given header, which holds no items."""
    return b"\x93NUMPY\x03\x00" + len(header).to_bytes(4, "little") + header


def _npy_with_utf_8_names(base, field, offset, shape) -> bytes:
    """An npy member of version 3.0 with two fields, which holds no items.

    A 3.0 header is in UTF-8. Read as Latin-1, the names of the two fields are
    the same one, and only the last field, a ``<u8`` at offset 0, is left.
    """
    header = (
        "{'descr': (%r, {'\\xc3\\xa9': (%r, %d), 'é': ('<u8', 0)}),"
        " 'fortran_order': False, 'shape': %r}" % (base, field, offset, shape)
    )
    return _npy_3_0(header.encode())


def _traced_peak(func) -> int:
    """Return the peak of the memory allocated while calling ``func``, in bytes."""
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        func()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    return peak - before


# a 3.0 header with a field name which is Latin-1, and not UTF-8
NOT_UTF_8 = b"{'descr': [('\xff', '<f8')], 'fortran_order': False, 'shape': ()}"
DTYPE_MSG = "the dtype of data.npy do not fit in the size of its items"


@pytest.mark.parametrize(
    "data_npy, msg",
    [
        (_npy_without_items(FOUR_GIB, (2,)), DTYPE_MSG),
        (_npy_without_items("(1073741824,)u1,(1073741824,)u1", (2,)), DTYPE_MSG),
        (_npy_without_items(FOUR_GIB + ",u8", (0,)), DTYPE_MSG),
        (_npy_without_items([("a", FOUR_GIB, (3,))], (2,)), DTYPE_MSG),
        (_npy_with_utf_8_names("|V8", FOUR_GIB, 0, (0,)), DTYPE_MSG),
        (
            _npy_with_utf_8_names("V", "<u8", 2**30, (2,)),
            "data.npy declares 2147483664 bytes",
        ),
        (_npy_3_0(NOT_UTF_8), "Cannot read the header of a NumPy array"),
    ],
    ids=[
        "size-0",
        "negative-size",
        "size-8",
        "sub-array",
        "utf-8-names",
        "utf-8-size",
        "no-utf-8",
    ],
)
def test_sparse_npz_member_with_crafted_header_is_rejected(data_npy, msg):
    # NumPy does not check that the fields of the first five dtypes fit in an
    # item, and an array of them reads outside its buffer. The two with items
    # of 8 bytes have none: NumPy 1.25 crashes when it copies them. The last
    # two headers are of version 3.0, which is read as NumPy reads it: the
    # dtype of one is of 8 bytes in Latin-1 and of 1 GiB in UTF-8, and the
    # other is not UTF-8.
    def rewrite(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        files[name] = _rewrite_zip(
            files[name], lambda members: members.update({"data.npy": data_npy})
        )

    dumped = _rewrite_zip(dumps(sparse.csr_array(np.eye(2))), rewrite)
    assert get_untrusted_types(data=dumped) == []

    def load():
        with pytest.raises(ValueError, match=msg):
            loads(dumped)

    load()  # imports and caches
    assert _traced_peak(load) < 1_000_000


@pytest.mark.parametrize(
    "npy_file",
    [b"\x93NUMPY\x04\x00", _npy_3_0(b"{'descr': '<f8'}".ljust(10_001))],
    ids=["version", "long"],
)
def test_read_npy_dtype_refuses_a_header_numpy_does_not_read(npy_file):
    # The sparse node has NumPy read a header first, for its shape, so these
    # two do not get to the function through it.
    with pytest.raises(ValueError, match="Cannot read the header of a NumPy array"):
        _read_npy_dtype(io.BytesIO(npy_file))


def test_sparse_npy_file_before_the_npz_is_rejected():
    # ``zipfile`` finds the npz after an npy file, which ``np.load`` would read
    # as an array instead, without any of the checks on the members of the npz
    def rewrite(files):
        (name,) = [name for name in files if name.endswith(".npz")]
        files[name] = _npy_without_items(FOUR_GIB, (2,)) + files[name]

    dumped = _rewrite_zip(dumps(sparse.csr_array(np.eye(2))), rewrite)

    def load():
        with pytest.raises(ValueError, match="not an npz file"):
            loads(dumped)

    load()  # imports and caches
    assert _traced_peak(load) < 1_000_000


def test_sparse_bsr_zero_block_is_rejected():
    x = sparse.bsr_array(np.arange(16.0).reshape(4, 4), blocksize=(2, 2))

    def corrupt(arrays):
        arrays["data"] = np.ones((arrays["data"].shape[0], 0, 2))

    dumped = _rewrite_sparse_npz(dumps(x), corrupt)
    with pytest.raises(ValueError, match="Invalid bsr_array structure"):
        loads(dumped)


def test_sparse_matrix_subclass_dump_raises():
    # named like a scipy matrix, so scipy 2.0's deprecation filter matches it
    class my_csr_matrix(sparse.csr_matrix):
        pass

    with suppress_spmatrix_deprecation():
        x = my_csr_matrix(np.eye(2))
    msg = "my_csr_matrix are not supported"
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(x)

    class MyCSRArray(sparse.csr_array):
        pass

    with pytest.raises(UnsupportedTypeException, match="MyCSRArray are not support"):
        dumps(MyCSRArray(np.eye(2)))


def test_sparse_dia_offsets_out_of_range_dump_raises():
    # the loader refuses these
    x = sparse.dia_array((np.ones((1, 4)), [4]), shape=(4, 4))
    with pytest.raises(UnsupportedTypeException, match="diagonals outside"):
        dumps(x)
    x = sparse.dia_array((np.ones((1, 4)), [0]), shape=(2**31 - 1, 4))
    assert x.offsets.dtype == np.int32
    with pytest.raises(UnsupportedTypeException, match="diagonals outside"):
        dumps(x)


def test_sparse_matrix_unsupported_format_dump_raises():
    # ``save_npz`` cannot write e.g. the lil format; skops says so up front
    with suppress_spmatrix_deprecation():
        x = sparse.lil_matrix(np.eye(2))
    with pytest.raises(UnsupportedTypeException, match="lil_matrix are not supported"):
        dumps(x)


@pytest.mark.parametrize("sparse_type", SPARSE_TYPES, ids=lambda t: t.__name__)
def test_sparse_type_untrusted_for_object_node(sparse_type):
    # Sparse types must stay untrusted for other loaders.
    type_name = get_type_name(sparse_type)

    def rewrite(files):
        schema = json.loads(files["schema.json"])
        assert schema["__loader__"] == "ObjectNode"
        schema["__module__"], schema["__class__"] = type_name.rsplit(".", 1)
        files["schema.json"] = json.dumps(schema).encode()

    data = _rewrite_zip(dumps(StandardScaler()), rewrite)
    assert type_name in get_untrusted_types(data=data)
    with pytest.raises(UntrustedTypesFoundException, match=sparse_type.__name__):
        loads(data)


def test_trusted_bool_raises(tmp_path):
    """Make sure trusted=True is no longer accepted."""
    f_name = tmp_path / "file.skops"
    dump(10, f_name)
    with pytest.raises(TypeError, match="trusted must be a list of strings"):
        load(f_name, trusted=True)  # pyrefly: ignore[bad-argument-type]

    with pytest.raises(TypeError, match="trusted must be a list of strings"):
        loads(dumps(10), trusted=True)  # pyrefly: ignore[bad-argument-type]


def test_defaultdict():
    """Test that we correctly restore a defaultdict."""
    obj = defaultdict(set)
    obj["foo"].add("bar")
    obj_loaded = loads(dumps(obj))
    assert obj_loaded == obj
    assert obj_loaded.default_factory == obj.default_factory


@pytest.mark.parametrize("cls", [dict, OrderedDict])
def test_dictionary(cls):
    obj = cls({1: 5, 6: 3, 2: 4})
    loaded_obj = loads(dumps(obj))
    assert obj == loaded_obj
    assert type(obj) is cls


def test_dictionary_with_property_value():
    # A ``property`` value is not saved, and the type of its key has to be
    # dropped with it, otherwise the remaining key types are paired with the
    # wrong keys on load, here giving the str key "1" instead of the int 1.
    obj = {"skipped": property(), 1: 5}
    loaded_obj = loads(dumps(obj))
    assert loaded_obj == {1: 5}


@pytest.mark.parametrize(
    "obj",
    [
        {1: "a", "1": "b"},
        {True: "a", "true": "b"},
        {1.5: "a", "1.5": "b"},
        {np.float64(1.0): "a", "1.0": "b"},
        {np.int64(1): "a", "1": "b"},
        {float("nan"): "a", float("nan"): "b"},
        {float("inf"): "a", "Infinity": "b"},
        OrderedDict({1: "a", "1": "b"}),
        defaultdict(str, {1: "a", "1": "b"}),
    ],
    ids=[
        "int",
        "bool",
        "float",
        "numpy-float",
        "numpy-int",
        "nan",
        "inf",
        "ordered",
        "default",
    ],
)
def test_dictionary_with_keys_colliding_in_json_raises(obj):
    # The keys of a dict are written as JSON strings, so these would be saved
    # under the same key and only one entry read back. Loading refuses such a
    # file, since its key types no longer match its entries, so it is refused
    # when it is saved. The error names the keys as they are in the dict.
    first_key = next(iter(obj))
    msg = re.escape(f"the keys {first_key!r} and")
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(obj)


@pytest.mark.parametrize("key", [(1, 2), 1j], ids=["tuple", "complex"])
def test_dictionary_with_key_not_supported_by_json_raises(key):
    # JSON only has keys of these types, so ``json.dumps`` refuses the rest
    msg = "keys must be str, int, float, bool or None"
    with pytest.raises(TypeError, match=msg):
        dumps({key: 1})


def test_dictionary_with_mixed_key_types():
    # bool keys are left out: they are rebuilt with ``bool("false")``, which
    # gives True, a separate issue
    obj = {
        1: "int",
        "x": "str",
        "2": "digit str",
        2.5: "float",
        np.int64(3): "numpy int",
        np.float32(4.5): "numpy float",
    }
    loaded_obj = loads(dumps(obj))
    assert loaded_obj == obj
    assert [type(key) for key in loaded_obj] == [type(key) for key in obj]


def test_datetime():
    obj = datetime.now()
    loaded_obj = loads(dumps(obj), trusted=[datetime])
    assert obj == loaded_obj
    assert type(obj) is datetime


@pytest.mark.parametrize(
    "obj",
    [
        ZoneInfo("UTC"),
        ZoneInfo("Europe/Paris"),
        timezone.utc,
        timezone(timedelta(hours=2)),
        timezone(timedelta(hours=-5, minutes=-30), "custom"),
        datetime(2020, 1, 1, tzinfo=ZoneInfo("Europe/Paris")),
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        time(1, 2, tzinfo=ZoneInfo("Asia/Tokyo")),
        time(1, 2, tzinfo=timezone(timedelta(hours=2))),
    ],
    ids=repr,
)
def test_timezone_aware(obj):
    # ZoneInfo reduces to a classmethod call and datetime.timezone to a 3-tuple
    # with a None state; neither was recognized as a constructor call, so these
    # objects could be dumped but not loaded, see gh-545.
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    # == on aware datetimes only compares the instant in time and == on
    # timezones only the offset, so also check that the timezone and its name
    # were restored.
    assert repr(loaded_obj) == repr(obj)


def test_zoneinfo_from_file_unsupported():
    # ZoneInfo objects created from a file object are not backed by a key that
    # could be loaded again, so dumping them is refused, as pickling is. Such
    # an object is otherwise indistinguishable from ZoneInfo(key). The file is
    # a minimal version 1 TZif file: no transitions and a single UTC offset.
    tzif = (
        b"TZif\x00"
        + bytes(15)
        # number of isut, isstd, leap, transition, type and abbreviation entries
        + struct.pack(">6l", 0, 0, 0, 0, 1, 4)
        # the single type entry: utoff, isdst, abbreviation index
        + struct.pack(">lbb", 0, 0, 0)
        + b"UTC\x00"
    )
    obj = ZoneInfo.from_file(io.BytesIO(tzif), key="UTC")
    assert repr(obj) == repr(ZoneInfo("UTC"))
    with pytest.raises(UnsupportedTypeException, match="ZoneInfo.from_file"):
        dumps(obj)


def test_slice():
    obj = slice(1, 2, 3)
    loaded_obj = loads(dumps(obj))
    assert obj == loaded_obj
    assert type(obj) is slice


def test_partial_with_attributes():
    # partial objects can carry attributes in their __dict__, which have to be
    # restored alongside the function and its arguments.
    obj = partial(np.add, 10)
    obj.__dict__["name"] = "add-ten"
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded_obj(5) == 15
    assert loaded_obj.__dict__ == {"name": "add-ten"}


# This class is here as opposed to inside the test because it needs to be importable.
reduce_calls = 0


class CustomReduce:
    def __init__(self, value):
        self.value = value

    def __reduce__(self):
        global reduce_calls
        reduce_calls += 1
        return (type(self), (self.value,))


def test_custom_reduce():
    obj = CustomReduce(10)
    dumped = dumps(obj)

    # make sure __reduce__ is called, once.
    assert reduce_calls == 1

    with pytest.raises(TypeError, match="Untrusted types found"):
        loads(dumped)

    loaded_obj = loads(dumps(obj), trusted=[CustomReduce])
    assert obj.value == loaded_obj.value


# This class is here as opposed to inside the test because it needs to be importable.
# It mimics Cython extension types with a ``__cinit__`` and no ``__reduce__``,
# such as ``pandas._libs.internals.BlockValuesRefs``, whose ``__reduce__``
# raises instead of returning a value.
class RaisingReduce:
    def __init__(self):
        self.x = 3

    def __reduce__(self):
        raise TypeError("no default __reduce__ due to non-trivial __cinit__")


def test_reduce_raises_falls_back_to_dict():
    # ``__reduce__`` is only called to probe for a constructor call; objects
    # whose ``__reduce__`` raises must still be persisted through ``__dict__``,
    # as they were before the probe was added, see gh-450.
    dumped = dumps(RaisingReduce())
    loaded_obj = loads(dumped, trusted=[RaisingReduce])
    assert type(loaded_obj) is RaisingReduce
    assert loaded_obj.x == 3


def test_loss_get_state_unsupported_reduce():
    # loss_get_state understands the two shapes of __reduce__ output produced by
    # scikit-learn's loss classes, and refuses anything else.
    class NotALoss:
        def __reduce__(self):
            return (str, ("not a loss",))

    with pytest.raises(ValueError, match="Unsupported __reduce__ output"):
        loss_get_state(NotALoss(), make_save_context())


def test_loss_node_does_not_import_before_audit(monkeypatch):
    """Regression test for https://github.com/skops-dev/skops/pull/506"""
    try:
        from sklearn._loss._loss import CyAbsoluteError
    except ImportError:
        pytest.skip("sklearn version does not have CyAbsoluteError")

    dumped = dumps(CyAbsoluteError())
    buffer = io.BytesIO()

    with ZipFile(io.BytesIO(dumped), "r") as src, ZipFile(buffer, "w") as dst:
        schema = json.loads(src.read("schema.json"))
        schema["__module__"] = "malicious_mod"
        schema["__class__"] = "Payload"

        for info in src.infolist():
            if info.filename == "schema.json":
                dst.writestr("schema.json", json.dumps(schema))
            else:
                dst.writestr(info, src.read(info.filename))

    dumped = buffer.getvalue()

    def fail_gettype(*args, **kwargs):
        raise AssertionError("gettype() should not be called before audit")

    monkeypatch.setattr("skops.io._sklearn.gettype", fail_gettype)

    with pytest.raises(UntrustedTypesFoundException, match="malicious_mod.Payload"):
        loads(dumped)


class CircularReferenceEstimator(BaseEstimator):
    """Estimator whose fitted attributes refer back to it, see gh-184."""

    def fit(self, X, y=None):
        self.list_: list[object] = [123, self, 456]
        self.dict_ = {"a": self.list_}
        self.list_.append(self.dict_)
        self.method_ = self.meth
        return self

    def meth(self):
        return "called"


def test_circular_references_are_persisted():
    # Regression test for gh-184: objects containing references to themselves,
    # directly, through containers, or through bound methods, used to raise a
    # RecursionError when dumped.
    estimator = CircularReferenceEstimator().fit(None)
    dumped = dumps(estimator)
    untrusted_types = get_untrusted_types(data=dumped)
    loaded = loads(dumped, trusted=untrusted_types)

    assert loaded.list_[0] == 123
    assert loaded.list_[1] is loaded
    assert loaded.list_[2] == 456
    assert loaded.list_[3] is loaded.dict_
    assert loaded.dict_["a"] is loaded.list_
    assert loaded.method_.__self__ is loaded
    assert loaded.method_() == "called"


@pytest.mark.parametrize("dict_type", [dict, OrderedDict])
def test_circular_reference_in_dict(dict_type):
    obj = dict_type(a=1)
    obj["self"] = obj
    loaded = loads(dumps(obj))
    assert type(loaded) is dict_type
    assert loaded["a"] == 1
    assert loaded["self"] is loaded


def test_circular_reference_in_list():
    obj: list[object] = [1]
    obj.append(obj)
    loaded = loads(dumps(obj))
    assert loaded[0] == 1
    assert loaded[1] is loaded


class DictSubclass(dict):
    pass


class ListSubclass(list):
    pass


class SetSubclass(set):
    pass


class DictWithAttrs(dict):
    """Dict subclass with a required constructor argument and an attribute."""

    def __init__(self, name, items):
        super().__init__(items)
        self.name = name


class ListWithAttrs(list):
    """List subclass with a required constructor argument and an attribute."""

    def __init__(self, name, items):
        super().__init__(items)
        self.name = name


class SetWithAttrs(set):
    """Set subclass with a required constructor argument and an attribute."""

    def __init__(self, name, items):
        super().__init__(items)
        self.name = name


CONTAINER_SUBCLASS_CASES = [
    pytest.param(DictSubclass, DictWithAttrs, {"a": 1, "b": 2}, id="dict"),
    pytest.param(ListSubclass, ListWithAttrs, [1, 2, 3], id="list"),
    pytest.param(SetSubclass, SetWithAttrs, {1, 2, 3}, id="set"),
]


@pytest.mark.parametrize("plain_subclass, with_attrs, items", CONTAINER_SUBCLASS_CASES)
def test_container_subclasses_round_trip(plain_subclass, with_attrs, items):
    obj = plain_subclass(items)
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is plain_subclass
    assert loaded == obj


@pytest.mark.parametrize("plain_subclass, with_attrs, items", CONTAINER_SUBCLASS_CASES)
def test_container_subclasses_keep_attributes(plain_subclass, with_attrs, items):
    # Like pickle, the instance of a subclass is created with __new__ and
    # filled in place, so its constructor does not have to accept the items,
    # and its attributes are saved and restored.
    obj = with_attrs("foo", items)
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is with_attrs
    assert loaded == obj
    assert loaded.name == "foo"


def test_container_attrs_saved_only_when_present():
    # A plain dict, list or set has no instance attributes, and neither has an
    # instance of a subclass without any, so their state has no "attrs" entry
    # and is the same as before. The entry holds the attributes as a dict.
    save_context = make_save_context()
    assert "attrs" not in dict_get_state({"a": 1}, save_context)
    assert "attrs" not in list_get_state([1], save_context)
    assert "attrs" not in set_get_state({1}, save_context)
    assert "attrs" not in dict_get_state(DictSubclass({"a": 1}), save_context)
    assert "attrs" not in list_get_state(ListSubclass([1]), save_context)
    assert "attrs" not in set_get_state(SetSubclass([1]), save_context)
    state = dict_get_state(DictWithAttrs("foo", {"a": 1}), save_context)
    assert state["attrs"]["__loader__"] == "DictNode"
    state = list_get_state(ListWithAttrs("foo", [1]), save_context)
    assert state["attrs"]["__loader__"] == "DictNode"
    state = set_get_state(SetWithAttrs("foo", [1]), save_context)
    assert state["attrs"]["__loader__"] == "DictNode"


class ListWithCustomState(list):
    """List subclass whose empty custom state must still reach __setstate__."""

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.restored = state


def test_container_empty_custom_state_is_saved():
    # A custom __getstate__ decides what is saved, an empty dict included, and
    # __setstate__ gets it back, as with pickle. Only the default state is
    # skipped when empty, see test_container_attrs_saved_only_when_present.
    obj = ListWithCustomState([1])
    state = list_get_state(obj, make_save_context())
    assert state["attrs"]["__loader__"] == "DictNode"
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded == obj
    assert loaded.restored == {}


class SlottedDict(dict):
    __slots__ = ("name",)


class SlottedList(list):
    __slots__ = ("name",)


class SlottedSet(set):
    __slots__ = ("name",)


class SlottedObject:
    __slots__ = ("name",)


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="the default __getstate__, which reports the slots, exists since 3.11",
)
@pytest.mark.parametrize(
    "slotted_type", [SlottedDict, SlottedList, SlottedSet, SlottedObject]
)
def test_slotted_round_trip(slotted_type):
    # The default __getstate__ of an object whose class defines __slots__
    # returns a (dict_state, slots_state) tuple, which is restored the way
    # pickle does it, by setting the slots one by one.
    obj = slotted_type()
    obj.name = "foo"
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is slotted_type
    assert loaded.name == "foo"


def test_bunch_round_trip():
    # sklearn's Bunch is a dict subclass which exposes its keys as attributes;
    # it is built for pickle's __new__ path and ignores its saved __dict__ in
    # its __setstate__, and behaves the same here.
    obj = Bunch(a=1, b=[2, 3])
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is Bunch
    assert loaded == obj
    assert loaded.a == 1
    assert loaded.b == [2, 3]
    loaded.c = 4
    assert loaded["c"] == 4


def test_circular_reference_through_list_subclass():
    obj = ListSubclass([1])
    obj.append(obj)
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded[0] == 1
    assert loaded[1] is loaded


def test_circular_reference_through_dict_subclass():
    obj = DictSubclass(a=1)
    obj["self"] = obj
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded["a"] == 1
    assert loaded["self"] is loaded


def test_circular_reference_through_defaultdict():
    obj: defaultdict[str, object] = defaultdict(list)
    obj["self"] = obj
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is defaultdict
    assert loaded.default_factory is list
    assert loaded["self"] is loaded


class DefaultDictWithAttrs(defaultdict):
    """defaultdict subclass with a fixed factory and an attribute."""

    owner: object

    def __init__(self, name):
        super().__init__(list)
        self.name = name


def test_defaultdict_subclass_keeps_type_and_attributes():
    # A defaultdict subclass used to be loaded as a plain defaultdict. Like
    # the other container subclasses it is created with __new__, which its
    # constructor, unlike with pickle, does not have to accept the factory for.
    obj = DefaultDictWithAttrs("foo")
    obj["a"].append(1)
    obj.owner = obj
    dumped = dumps(obj)
    assert get_untrusted_types(data=dumped) == [
        f"{get_module(DefaultDictWithAttrs)}.DefaultDictWithAttrs"
    ]
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is DefaultDictWithAttrs
    assert loaded == obj
    assert loaded.default_factory is list
    assert loaded.name == "foo"
    assert loaded.owner is loaded


class SetCountingUpdates(set):
    """Set subclass whose overridden ``update`` needs its constructor to run."""

    def __init__(self, items=()):
        self.updates = 0
        super().__init__(items)

    def update(self, *args):
        self.updates += 1
        super().update(*args)


def test_set_subclass_overriding_update_round_trip():
    # The items are added with the built-in set.update, as the constructor
    # would, so the override does not run on an instance without attributes.
    obj = SetCountingUpdates()
    obj.update({1, 2})
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is SetCountingUpdates
    assert loaded == obj
    assert loaded.updates == 1


def test_defaultdict_non_string_keys():
    # the instance used to be built from the items as keyword arguments
    obj = defaultdict(list, {1: [2], 3: [4]})
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded) is defaultdict
    assert loaded.default_factory is list
    assert loaded == obj


@pytest.mark.parametrize("plain_subclass, with_attrs, items", CONTAINER_SUBCLASS_CASES)
def test_circular_reference_through_container_attribute(
    plain_subclass, with_attrs, items
):
    obj = with_attrs("foo", items)
    obj.owner = obj
    dumped = dumps(obj)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded.owner is loaded
    assert loaded.name == "foo"


class SetHolder:
    """Object which is a member of one of its own attributes."""

    members: set


@pytest.mark.parametrize("container_type", [set, SetSubclass])
def test_circular_reference_through_set(container_type):
    holder = SetHolder()
    holder.members = container_type({holder})
    dumped = dumps(holder)
    loaded = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded.members) is container_type
    (member,) = loaded.members
    assert member is loaded


def _tuple_referencing_itself():
    obj = ([],)
    obj[0].append(obj)
    return obj


def _object_array_referencing_itself():
    obj = np.empty(1, dtype=object)
    obj[0] = obj
    return obj


@pytest.mark.parametrize(
    "make_obj, type_name",
    [
        (_tuple_referencing_itself, "tuple"),
        (_object_array_referencing_itself, "ndarray"),
    ],
)
def test_circular_reference_through_unsupported_type_raises(make_obj, type_name):
    # A tuple or an array cannot be handed out before its items are
    # constructed, so a reference to it from one of its items cannot be
    # reconstructed. Refuse it when saving instead of producing a file that
    # cannot be loaded.
    msg = f"Objects of type {type_name} which contain a reference to themselves"
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(make_obj())


def test_shared_references_are_saved_in_full():
    # Only a reference back to an object whose state is being saved is stored
    # as a reference. An object which appears several times without referring
    # to itself is saved in full each time, as before, so that the file format
    # of such objects does not change. Loading still resolves them to the same
    # instance.
    shared = [1, 2]
    dumped = dumps({"a": shared, "b": shared})
    with ZipFile(io.BytesIO(dumped), "r") as zip_file:
        schema = zip_file.read("schema.json").decode()
    assert "CachedNode" not in schema

    loaded = loads(dumped)
    assert loaded["a"] == [1, 2]
    assert loaded["a"] is loaded["b"]


class EstimatorInheritingMethods(BaseEstimator):
    """Its methods are defined in ``sklearn.base``, not in this module."""


def test_method_defined_in_other_module():
    # The module saved for a bound method is the module of the owner's class,
    # which MethodNode checks the file against, not the module where the method
    # is defined. Files of inherited methods used to be rejected as corrupted.
    method = EstimatorInheritingMethods().get_params
    state = get_state(method, make_save_context())
    assert state["__module__"] == __name__

    dumped = dumps(method)
    untrusted_types = get_untrusted_types(data=dumped)
    assert f"{__name__}.EstimatorInheritingMethods.get_params" in untrusted_types
    loaded = loads(dumped, trusted=untrusted_types)
    assert loaded() == method()
