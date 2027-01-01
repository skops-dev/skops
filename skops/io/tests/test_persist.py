import array
import copyreg
import importlib
import inspect
import io
import itertools
import json
import operator
import os
import random
import re
import struct
import sys
import threading
import types
import warnings
from collections import Counter, OrderedDict, defaultdict, deque, namedtuple
from datetime import datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
from functools import partial, wraps
from pathlib import Path
from typing import NamedTuple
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
from sklearn.neighbors import KDTree, KNeighborsClassifier, KNeighborsRegressor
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
from skops.io._general import _NEWOBJ, object_get_state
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
from skops.io._utils import LoadContext, _get_state, get_module, get_state, gettype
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

    def dict_items(state):
        # the items of a dict with str keys, by key
        assert state["__loader__"] == "ObjectNode"
        assert state["__class__"] == "dict"
        return {json.loads(key["content"]): value for key, value in state["dictitems"]}

    # check both the top level state and the nested state
    top = dict_items(schema["state"])
    states = (top, dict_items(top["nested_"]))
    for key, val_expected in expected.items():
        for state in states:
            val_state = state[key]
            assert "__loader__" in val_state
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
        untrusted_types = get_untrusted_types(data=dumped)
        y = loads(dumped, trusted=untrusted_types)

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

    untrusted_types = get_untrusted_types(data=dumped)
    y = loads(dumped, trusted=untrusted_types)

    assert isinstance(y, sparray_type)
    assert_params_equal(x.__dict__, y.__dict__)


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


class StaticmethodReducingToItsClass(staticmethod):
    def __reduce__(self):
        return (type(self), (self.__func__,))


def test_descriptor_subclass_with_usable_reduce_is_saved():
    obj = StaticmethodReducingToItsClass(len)
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is StaticmethodReducingToItsClass
    assert loaded_obj.__func__ is len


@pytest.mark.parametrize(
    "obj",
    [property(), staticmethod(len), classmethod(len)],
    ids=["property", "staticmethod", "classmethod"],
)
def test_dictionary_with_descriptor_value_raises(obj):
    # These cannot be saved, as with pickle. A property's entry used to be left
    # out of the dict silently; a staticmethod or classmethod lost its function.
    with pytest.raises(UnsupportedTypeException, match=type(obj).__name__):
        dumps({"skipped": obj, 1: 5})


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
        {True: "a", False: "b", None: "c"},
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
        "bool-none",
        "ordered",
        "default",
    ],
)
def test_dictionary_with_keys_colliding_in_json(obj):
    # The keys of a dict used to be written as JSON strings, so these were
    # saved under the same key and refused. Keys are saved like any other
    # object since protocol 3, and every key comes back with its type.
    loaded_obj = loads(dumps(obj))
    assert type(loaded_obj) is type(obj)
    assert repr(loaded_obj) == repr(obj)
    assert [type(key) for key in loaded_obj] == [type(key) for key in obj]


@pytest.mark.parametrize(
    "key", [(1, 2), 1j, frozenset({1})], ids=["tuple", "complex", "frozenset"]
)
def test_dictionary_with_key_not_supported_by_json(key):
    # JSON only has keys of a few types, which used to limit the keys of a dict
    dumped = dumps({key: 1})
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded_obj == {key: 1}
    assert type(next(iter(loaded_obj))) is type(key)


def test_dictionary_with_mixed_key_types():
    obj = {
        1: "int",
        "x": "str",
        "2": "digit str",
        2.5: "float",
        False: "bool",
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


class ZoneInfoSubclass(ZoneInfo):
    pass


def test_zoneinfo_subclass():
    obj = ZoneInfoSubclass("Europe/Paris")
    loaded_obj = loads(dumps(obj), trusted=[ZoneInfoSubclass])
    assert type(loaded_obj) is ZoneInfoSubclass
    assert loaded_obj.key == "Europe/Paris"


@pytest.mark.parametrize("cls", [ZoneInfo, ZoneInfoSubclass])
def test_zoneinfo_from_file_unsupported(cls):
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
    obj = cls.from_file(io.BytesIO(tzif), key="UTC")
    assert repr(obj) == repr(cls("UTC"))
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
    # instance of a subclass without any, so their state has no "state" entry.
    # The entry holds the attributes as a dict.
    save_context = make_save_context()
    for obj in [
        {"a": 1},
        [1],
        {1},
        DictSubclass({"a": 1}),
        ListSubclass([1]),
        SetSubclass([1]),
    ]:
        assert "state" not in object_get_state(obj, save_context)
    for obj in [
        DictWithAttrs("foo", {"a": 1}),
        ListWithAttrs("foo", [1]),
        SetWithAttrs("foo", [1]),
    ]:
        state = object_get_state(obj, save_context)
        assert state["state"]["__loader__"] == "ObjectNode"
        assert state["state"]["__class__"] == "dict"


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
    state = object_get_state(obj, make_save_context())
    assert state["state"]["__class__"] == "dict"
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


########################################################################
# Objects saved through pickle's reduce protocol (``ObjectNode``)
########################################################################


@pytest.mark.parametrize(
    "obj",
    [
        1 + 2j,
        complex(-0.0, float("inf")),
        deque(),
        deque([1, "a", None]),
        deque([1, 2], maxlen=3),
        deque([deque([1j]), {"a": 1}]),
    ],
    ids=repr,
)
def test_complex_and_deque(obj):
    # Only the type of these objects used to be saved, so they were loaded as
    # ``0j`` and as an empty deque without a maxlen, see gh-589.
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded_obj) is type(obj)
    # repr also covers the sign of zero and maxlen, which == ignores
    assert repr(loaded_obj) == repr(obj)


class DequeSubclass(deque):
    pass


class ComplexSubclass(complex):
    pass


@pytest.mark.parametrize(
    "obj", [DequeSubclass([1, 2], maxlen=3), ComplexSubclass(1, -2)], ids=repr
)
def test_complex_and_deque_subclasses(obj):
    obj.name = "foo"
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert getattr(loaded_obj, "maxlen", None) == getattr(obj, "maxlen", None)
    assert loaded_obj.name == "foo"


def test_deque_containing_itself():
    obj: deque = deque([1])
    obj.append(obj)
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert loaded_obj[0] == 1
    assert loaded_obj[1] is loaded_obj


class Color(IntEnum):
    RED = 1


Point = namedtuple("Point", "x y")


@pytest.mark.parametrize(
    "obj",
    [
        OrderedDict(b=1, a=2),
        Counter("abracadabra"),
        Point(1, (2, 3)),
        frozenset({1, 2}),
        range(1, 10, 3),
        Fraction(1, 3),
        Decimal("1.10"),
        Color.RED,
        partial(int, base=2),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
    ],
    ids=lambda obj: type(obj).__name__,
)
def test_standard_library_objects(obj):
    # Saved through their reduce value, like pickle does
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=get_untrusted_types(data=dumped))
    assert type(loaded_obj) is type(obj)
    assert repr(loaded_obj) == repr(obj)


def test_int_subclass_keeps_its_type():
    # JSON used to be used for anything ``json.dumps`` accepts, which loaded an
    # IntEnum member as a plain int; only the exact JSON types are now
    dumped = dumps({"color": Color.RED})
    assert get_untrusted_types(data=dumped) == [f"{__name__}.Color"]
    loaded_obj = loads(dumped, trusted=[Color])
    assert loaded_obj["color"] is Color.RED


class NewArgsEx:
    """Created by ``__new__`` with keyword arguments, see ``__getnewargs_ex__``."""

    created_with: tuple[int, int]
    other: int

    def __new__(cls, a, *, b):
        obj = super().__new__(cls)
        obj.created_with = (a, b)
        return obj

    def __getnewargs_ex__(self):
        a, b = self.created_with
        return (a,), {"b": b}


def test_getnewargs_ex():
    obj = NewArgsEx(1, b=2)
    obj.other = 3
    dumped = dumps(obj)
    loaded_obj = loads(dumped, trusted=[NewArgsEx])
    assert type(loaded_obj) is NewArgsEx
    assert loaded_obj.created_with == (1, 2)
    assert loaded_obj.other == 3


def _make_list_like():
    return ListLikeReducingToFunction()


class ListLikeReducingToFunction:
    # not a list: its items only exist in its reduce value
    _items: list

    def __init__(self, items=()):
        self._items = list(items)

    def append(self, item):
        self._items.append(item)

    def __reduce__(self):
        return _make_list_like, (), None, iter(self._items)


def test_items_with_another_callable_are_refused():
    # The items would be lost, since the object is created like an object
    # without a reduce value of its own when its callable is not its class.
    with pytest.raises(UnsupportedTypeException, match="reduce to a call of"):
        dumps(ListLikeReducingToFunction([1, 2]))


def _rebuild(cls):
    return cls()


class DictReducingToFunction(dict):
    def __reduce__(self):
        return _rebuild, (type(self),), None, None, iter(self.items())


class ListReducingToFunction(list):
    def __reduce__(self):
        return _rebuild, (type(self),), None, iter(self)


@pytest.mark.parametrize(
    "obj",
    [DictReducingToFunction({"a": 1, 2: "b"}), ListReducingToFunction([1, "a"])],
    ids=lambda obj: type(obj).__name__,
)
def test_container_reducing_to_another_callable_keeps_its_items(obj):
    # A dict or list (subclass) is created with ``__new__`` and given its items
    # and attributes, as for any container whose reduce value is not used.
    obj.x = 1
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.__dict__ == {"x": 1}


def _schema_of(data: bytes) -> dict:
    with ZipFile(io.BytesIO(data)) as zip_file:
        return json.loads(zip_file.read("schema.json"))


def _file_of(schema: dict) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
    return buffer.getvalue()


# ids which no object of a dump has, being addresses of objects
JSON_ONE = {
    "__class__": "str",
    "__module__": "builtins",
    "__loader__": "JsonNode",
    "content": "1",
    "is_json": True,
    "__id__": 1,
}


@pytest.mark.parametrize(
    "change",
    [
        {"call": "type"},
        {"args": [JSON_ONE]},
        {"kwargs": {"C": JSON_ONE}},
        {"listitems": [JSON_ONE]},
        {"dictitems": [[JSON_ONE, JSON_ONE]]},
    ],
    ids=["call", "args", "kwargs", "listitems", "dictitems"],
)
def test_default_trusted_estimator_only_created_with_new(change):
    # scikit-learn estimators are trusted by default to be created with
    # ``__new__`` and given their state, which is how they are saved, and all
    # a file could do with them up to protocol 2. A file creating one any
    # other way has to have the type trusted explicitly.
    schema = _schema_of(dumps(LogisticRegression()))
    assert get_untrusted_types(data=_file_of(schema)) == []
    schema.update(change)
    name = "sklearn.linear_model._logistic.LogisticRegression"
    assert get_untrusted_types(data=_file_of(schema)) == [name]


@pytest.mark.parametrize("name", ["builtins.eval", "numpy.typing.NDArray"])
def test_object_node_only_calls_a_class(name, tmp_path):
    # A file naming something else than a class must not get it called with
    # the arguments it gives, even once the name is trusted.
    marker = tmp_path / "marker"
    module, _, attr = name.rpartition(".")
    schema = _schema_of(dumps(ZoneInfo("UTC")))
    schema["args"][0]["content"] = json.dumps(f"open({str(marker)!r}, 'w')")
    schema.update({"__module__": module, "__class__": attr})
    data = _file_of(schema)

    assert get_untrusted_types(data=data) == [name]
    with pytest.raises(ValueError, match=f"Expected a class, got {name}"):
        loads(data, trusted=[name])
    assert not marker.exists()


@pytest.mark.parametrize("name", ["numpy.memmap", "numpy.ndarray", "numpy.float64"])
def test_object_node_refuses_numpy_classes(name, tmp_path):
    # NumPy arrays and scalars are saved through ``NdArrayNode``, so a file
    # naming one of their classes here is crafted. Called with the arguments
    # below, a trusted ``numpy.memmap`` would create the file.
    path = tmp_path / "memmap"
    module, _, attr = name.rpartition(".")
    args = _schema_of(dumps([str(path), "uint8", "w+", 0, [4]]))["listitems"]
    schema = {
        "__class__": attr,
        "__module__": module,
        "__loader__": "ObjectNode",
        "call": "type",
        "args": args,
        "protocol": PROTOCOL,
        "__id__": 1,
    }
    data = _file_of(schema)
    with pytest.raises(ValueError, match=f"NumPy array or scalar type, got {name}"):
        loads(data, trusted=get_untrusted_types(data=data))
    assert not path.exists()


def _set_state(obj, state):
    obj.__dict__.update(state)


class ListLikeWithStateSetter:
    # not a list: its items only exist in its reduce value
    def __init__(self, items=()):
        self._items = list(items)

    def append(self, item):
        self._items.append(item)

    def __reduce_ex__(self, protocol):
        return type(self), (), {"a": 1}, iter(self._items), None, _set_state


def test_items_with_a_state_setter_are_refused():
    # A state setter is a callable which is not used, so the object would be
    # created without it, and its items lost.
    with pytest.raises(UnsupportedTypeException, match="a state setter with items"):
        dumps(ListLikeWithStateSetter([1, 2]))


class ListWithStateSetter(list):
    b: int

    def __reduce_ex__(self, protocol):
        return type(self), (), {"a": 1}, iter(self), None, _set_state


def test_list_with_a_state_setter_keeps_its_items():
    # A list (subclass) keeps its items and ``__dict__``; the setter is not used.
    obj = ListWithStateSetter([1, 2])
    obj.b = 2
    loaded_obj = loads(dumps(obj), trusted=[ListWithStateSetter])
    assert loaded_obj == [1, 2]
    assert loaded_obj.__dict__ == {"b": 2}


class ListReduceRaises(list):
    def __reduce_ex__(self, protocol):
        raise TypeError("not reducible")


class DictReduceRaises(dict):
    def __reduce_ex__(self, protocol):
        raise TypeError("not reducible")


@pytest.mark.parametrize(
    "obj", [ListReduceRaises([1, 2]), DictReduceRaises({"a": 1, 2: "b"})]
)
def test_container_whose_reduce_raises_keeps_its_items(obj):
    obj.x = 3
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.__dict__ == {"x": 3}


@pytest.mark.parametrize("item", [1, [1, 2]])
def test_zero_dimensional_object_array_is_refused(item):
    # A 0-d array has no items to save, even when its single cell is a list.
    obj = np.empty((), dtype=object)
    obj[()] = item
    with pytest.raises(UnsupportedTypeException, match="0-dimensional"):
        dumps(obj)


def test_containers_trusted_by_default_in_the_forms_they_are_saved():
    obj = [
        [1],
        {"a": 1},
        {1},
        (1, 2),
        slice(1, None, 2),
        OrderedDict(a=1),
        defaultdict(list, a=[1]),
    ]
    assert get_untrusted_types(data=dumps(obj)) == []


@pytest.mark.parametrize(
    "obj, change, name",
    [
        ((1,), {"args": [JSON_ONE]}, "builtins.tuple"),
        ((1,), {"kwargs": {"x": JSON_ONE}}, "builtins.tuple"),
        ([1], {"args": [JSON_ONE]}, "builtins.list"),
        ({"a": 1}, {"call": "type", "args": [JSON_ONE]}, "builtins.dict"),
        ({1}, {"args": [JSON_ONE]}, "builtins.set"),
        (slice(1, 2), {"args": [JSON_ONE] * 4}, "builtins.slice"),
        (OrderedDict(a=1), {"args": [JSON_ONE]}, "collections.OrderedDict"),
        # the form it used to be saved in, a call of the class with the
        # default factory, which would come before the dict exists
        (defaultdict(list), {"call": "type"}, "collections.defaultdict"),
    ],
)
def test_containers_trusted_by_default_only_in_the_forms_they_are_saved(
    obj, change, name
):
    schema = _schema_of(dumps(obj))
    schema.update(change)
    assert get_untrusted_types(data=_file_of(schema)) == [name]


def test_tuple_of_an_array_is_not_trusted_by_default():
    # An array of a zero-sized dtype takes no space in the file, whatever its
    # shape, and a tuple created from it would hold one object per cell.
    schema = _schema_of(dumps((1,)))
    schema["args"] = [
        {
            "__class__": "ndarray",
            "__module__": "numpy",
            "__loader__": "NdArrayNode",
            "__id__": 1,
            "type": "numpy",
            "file": "array.npy",
        }
    ]
    array = io.BytesIO()
    np.save(array, np.empty(10**9, dtype="V0"))
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
        zip_file.writestr("array.npy", array.getvalue())
    data = buffer.getvalue()

    assert get_untrusted_types(data=data) == ["builtins.tuple"]
    with pytest.raises(UntrustedTypesFoundException, match="builtins.tuple"):
        loads(data)


class ReducesToGlobalName:
    x: int

    def __reduce__(self):
        return "REDUCED_TO_GLOBAL_NAME"


REDUCED_TO_GLOBAL_NAME = ReducesToGlobalName()


def test_object_reducing_to_a_global_name_is_saved_with_its_state():
    # Pickle saves such an object by reference, which skops does not do; it is
    # created with ``__new__`` and given its attributes instead.
    obj = ReducesToGlobalName()
    obj.x = 1
    loaded_obj = loads(dumps(obj), trusted=[ReducesToGlobalName])
    assert type(loaded_obj) is ReducesToGlobalName
    assert loaded_obj.__dict__ == {"x": 1}


class AppendOnly:
    # list items are added with ``append`` when there is no ``extend``
    def __init__(self):
        self.items = []

    def append(self, item):
        self.items.append(item)

    def __reduce__(self):
        return type(self), (), None, iter(self.items)


def test_list_items_added_with_append():
    obj = AppendOnly()
    obj.append(1)
    obj.append("a")
    loaded_obj = loads(dumps(obj), trusted=[AppendOnly])
    assert loaded_obj.items == [1, "a"]


class CounterSubclass(Counter):
    pass


@pytest.mark.parametrize("cls", [Counter, CounterSubclass])
def test_counter_keeps_its_attributes(cls):
    # ``Counter`` reduces without its attributes, which pickle then loses; they
    # are saved as for any other dict subclass.
    obj = cls({"a": 2})
    obj.label = "metadata"
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is cls
    assert loaded_obj == obj
    assert loaded_obj.__dict__ == {"label": "metadata"}


def _raise_type_error(self, protocol):
    raise TypeError("not reducible")


class TupleReduceRaises(tuple):
    __reduce_ex__ = _raise_type_error


class FrozensetReduceRaises(frozenset):
    __reduce_ex__ = _raise_type_error


class StrReduceRaises(str):
    __reduce_ex__ = _raise_type_error


class IntReduceRaises(int):
    __reduce_ex__ = _raise_type_error


class FloatReduceRaises(float):
    __reduce_ex__ = _raise_type_error


class ComplexReduceRaises(complex):
    __reduce_ex__ = _raise_type_error


class StrReducingToStr(str):
    def __reduce__(self):
        return str, (str(self),)

    def __str__(self):
        # not the value, which is read with ``str.__str__``
        return "overridden"


@pytest.mark.parametrize(
    "obj",
    [
        TupleReduceRaises((1, [2])),
        FrozensetReduceRaises({1, 2}),
        StrReduceRaises("abc"),
        IntReduceRaises(5),
        FloatReduceRaises(1.5),
        ComplexReduceRaises(1 + 2j),
        StrReducingToStr("abc"),
    ],
    ids=lambda obj: type(obj).__name__,
)
def test_immutable_subclass_without_usable_reduce_keeps_its_value(obj):
    # When its reduce value cannot be used, the object is created with
    # ``__new__``, which needs the value of the immutable built-in it derives
    # from, and given its attributes. The value of a ``complex`` is not
    # trusted by default.
    obj.x = 1
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.__dict__ == {"x": 1}


class NamedTupleReduceRaises(NamedTuple):
    a: int
    b: list

    __reduce_ex__ = _raise_type_error  # type: ignore[assignment]


_PairBase = namedtuple("_PairBase", "a b")


class PairReducingToFactory(_PairBase):
    def __reduce__(self):
        return _make_pair, (self.a, self.b)


def _make_pair(a, b):
    return PairReducingToFactory(a, b)


@pytest.mark.parametrize(
    "obj",
    [NamedTupleReduceRaises(1, [2]), PairReducingToFactory(1, [2])],
    ids=lambda obj: type(obj).__name__,
)
def test_named_tuple_without_usable_reduce_keeps_its_value(obj):
    # Its ``__new__`` takes one argument per field, not the tuple of them.
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj


class DequeReduceRaises(deque):
    __reduce_ex__ = _raise_type_error


class ArrayReduceRaises(array.array):
    __reduce_ex__ = _raise_type_error


class StrWithTwoArgumentNew(str):
    def __new__(cls, a, b):
        return super().__new__(cls, a + b)

    __reduce_ex__ = _raise_type_error


@pytest.mark.parametrize(
    "obj",
    [
        DequeReduceRaises([1, 2], maxlen=3),
        ArrayReduceRaises("i", [1, 2]),
        StrWithTwoArgumentNew("a", "b"),
    ],
    ids=["deque", "array", "str-new-with-other-arguments"],
)
def test_value_the_fallback_cannot_save_is_refused(obj):
    # The items of a ``deque`` or ``array.array`` subclass, or the value of a
    # ``str`` subclass whose ``__new__`` takes other arguments, cannot be saved
    # when the reduce value of the object cannot be used, even with attributes
    # which are. Saving raises instead of writing a file which loads another
    # value, or fails to load.
    obj.x = 1
    with pytest.raises(UnsupportedTypeException, match="are not supported"):
        dumps(obj)


def _make_nothing(*args):
    return None


class PartialReduceRaises(partial):
    __reduce_ex__ = _raise_type_error


class PartialReducingToFactory(partial):
    def __reduce__(self):
        return (_make_nothing, ())


@pytest.mark.parametrize(
    "cls", [PartialReduceRaises, PartialReducingToFactory], ids=["raises", "factory"]
)
def test_fallback_refuses_what_its_c_base_cannot_create_empty(cls):
    # Loading would call ``partial.__new__`` without a function, and fail; its
    # function and arguments are not in its state either.
    obj = cls(max, 1)
    obj.x = 1
    with pytest.raises(UnsupportedTypeException, match="are not supported"):
        dumps(obj)


class ListCountingDel(list):
    deleted = 0

    __reduce_ex__ = _raise_type_error

    def __del__(self):
        type(self).deleted += 1


def test_fallback_makes_no_instance_of_the_class_when_saving():
    # A throwaway instance would run ``__del__`` while saving.
    obj = ListCountingDel([1])
    ListCountingDel.deleted = 0
    dumps(obj)
    assert ListCountingDel.deleted == 0


class ErrorReducingToFactory(ValueError):
    code: int

    def __reduce__(self):
        return (_make_nothing, ())


class ErrorWithOwnNew(ValueError):
    def __new__(cls, message):
        return super().__new__(cls, message)

    def __reduce__(self):
        return (_make_nothing, ())


def test_fallback_keeps_the_arguments_of_an_exception():
    obj = ErrorReducingToFactory("boom", 3)
    obj.code = 7
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is ErrorReducingToFactory
    assert loaded_obj.args == ("boom", 3)
    assert loaded_obj.code == 7


class NeedsArgumentReduceRaises:
    def __new__(cls, a):
        return super().__new__(cls)

    __reduce_ex__ = _raise_type_error


class ListNeedsArgumentReduceRaises(list):
    def __new__(cls, a):
        return super().__new__(cls)

    __reduce_ex__ = _raise_type_error


class TakesAnyArgumentsReduceRaises:
    x: int

    def __new__(cls, *args):
        return super().__new__(cls)

    __reduce_ex__ = _raise_type_error


@pytest.mark.parametrize(
    "cls", [NeedsArgumentReduceRaises, ListNeedsArgumentReduceRaises]
)
def test_fallback_refuses_a_new_which_needs_arguments(cls):
    # Loading would call ``__new__`` with no arguments, and fail.
    obj = cls([1])
    obj.x = 1
    with pytest.raises(UnsupportedTypeException, match="__new__ needs arguments"):
        dumps(obj)


class NewWithTypeCheckingAnnotationReduceRaises:
    x: int

    def __new__(cls, a=None):
        return super().__new__(cls)

    __reduce_ex__ = _raise_type_error


def _annotation_of_a_name_only_imported_for_type_checking(format):
    raise NameError("name '_OnlyForTypeChecking' is not defined")


# Python 3.14 evaluates annotations lazily, by calling ``__annotate__``.
NewWithTypeCheckingAnnotationReduceRaises.__new__.__annotate__ = (  # type: ignore[attr-defined]
    _annotation_of_a_name_only_imported_for_type_checking
)


class DefaultdictWithNewAndReduce(defaultdict):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __reduce__(self):
        return (_make_nothing, ())


class DefaultdictNeedingArgument(defaultdict):
    def __new__(cls, a, *args):
        return super().__new__(cls)

    def __init__(self, a, *args):
        super().__init__(*args)

    def __reduce__(self):
        return (_make_nothing, ())


def test_fallback_new_check_evaluates_no_annotations():
    # On Python 3.14 a lazy annotation of a name imported only for type
    # checking would raise ``NameError`` if it was evaluated.
    obj = NewWithTypeCheckingAnnotationReduceRaises()
    obj.x = 1
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert loaded_obj.x == 1


def test_fallback_new_check_of_a_defaultdict_takes_no_arguments():
    # Loading calls ``__new__`` of a defaultdict without its factory.
    obj = DefaultdictWithNewAndReduce(list, a=[1])
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is DefaultdictWithNewAndReduce
    assert loaded_obj.default_factory is list
    assert dict(loaded_obj) == {"a": [1]}

    with pytest.raises(UnsupportedTypeException, match="__new__ needs arguments"):
        dumps(DefaultdictNeedingArgument(1, list))


def test_fallback_keeps_an_object_whose_new_takes_no_arguments_too():
    obj = TakesAnyArgumentsReduceRaises(1)
    obj.x = 1
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is TakesAnyArgumentsReduceRaises
    assert loaded_obj.x == 1


class OSErrorReducingToFactory(OSError):
    def __reduce__(self):
        return (_make_nothing, ())


class StopIterationReducingToFactory(StopIteration):
    def __reduce__(self):
        return (_make_nothing, ())


@pytest.mark.parametrize(
    "obj",
    [
        OSErrorReducingToFactory(2, "missing", "f.txt"),
        StopIterationReducingToFactory(5),
    ],
    ids=["OSError", "StopIteration"],
)
def test_fallback_refuses_an_exception_with_fields_of_its_own(obj):
    # Their fields, e.g. ``errno`` or ``value``, are set by ``__init__``,
    # which loading does not call.
    with pytest.raises(UnsupportedTypeException, match="arguments of"):
        dumps(obj)


class BytesWithOwnBuffer(bytes):
    __reduce_ex__ = _raise_type_error

    def __buffer__(self, flags):
        return memoryview(b"EVIL")


class BytearrayWithOwnBuffer(bytearray):
    __reduce_ex__ = _raise_type_error

    def __buffer__(self, flags):
        return memoryview(b"EVIL")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="__buffer__ is new in 3.12")
@pytest.mark.parametrize("cls", [BytesWithOwnBuffer, BytearrayWithOwnBuffer])
def test_fallback_reads_bytes_with_the_methods_of_the_base(cls):
    obj = cls(b"good")
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is cls
    # read like the saving code does, not through ``__buffer__``
    assert bytes(cls.__mro__[1].__iter__(loaded_obj)) == b"good"


class CountReduceRaises(itertools.count):
    __reduce_ex__ = _raise_type_error


class HoldsALock:
    def __init__(self):
        self.lock = threading.RLock()


class _SetstateMixin:
    def __setstate__(self, state):
        self.__dict__.update(state)


class CountWithPythonSetstate(_SetstateMixin, itertools.count):
    __reduce_ex__ = _raise_type_error


class SeedSequenceSubclass(np.random.SeedSequence):
    pass


class SeedSequenceWithPythonState(np.random.SeedSequence):
    # Cython pickles ``SeedSequence`` without calling ``__getstate__``
    def __getstate__(self):
        return dict(vars(self))

    def __setstate__(self, state):
        self.__dict__.update(state)


def _with_attribute(obj):
    obj.x = 1
    return obj


@pytest.mark.parametrize(
    "obj",
    [
        HoldsALock(),
        CountReduceRaises(5),
        np.random.SeedSequence(12345),
        _with_attribute(SeedSequenceSubclass(12345)),
        _with_attribute(CountWithPythonSetstate(5)),
        pytest.param(
            _with_attribute(SeedSequenceWithPythonState(12345)),
            marks=pytest.mark.skipif(
                "__setstate_cython__" not in vars(np.random.SeedSequence),
                reason="SeedSequence is pickled by Cython's code from NumPy 2 on",
            ),
        ),
    ],
    ids=[
        "lock",
        "itertools-count",
        "cython-own-reduce-function",
        "cython-subclass-with-attributes",
        "setstate-from-python",
        "state-of-a-python-subclass-of-a-cython-pickled-class",
    ],
)
def test_fallback_refuses_what_a_c_base_compared_by_identity_keeps(obj):
    # Neither saves its data through ``__getstate__`` and ``__setstate__``:
    # a lock would load as a new one, as pickle refuses, a ``count`` as
    # ``count(0)``, and a ``SeedSequence`` without its entropy.
    with pytest.raises(UnsupportedTypeException, match="cannot be saved"):
        dumps(obj)


def test_fallback_keeps_a_c_base_without_fields_of_its_own():
    # Nothing is kept outside of what the state saves.
    obj = np.random.bit_generator.SeedlessSeedSequence()
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is type(obj)


class TzinfoAndList(tzinfo, list):
    __reduce_ex__ = _raise_type_error


class TzinfoAndDict(tzinfo, dict):
    __reduce_ex__ = _raise_type_error


class TypeAndOSError(TypeError, OSError):
    def __reduce__(self):
        return (_make_nothing, ())


@pytest.mark.parametrize(
    "obj, msg",
    [
        (TzinfoAndList([1, 2]), "cannot be created"),
        (TzinfoAndDict(a=1), "cannot be created"),
        (TypeAndOSError(2, "missing"), "arguments of OSError"),
    ],
    ids=["tzinfo-list", "tzinfo-dict", "TypeError-OSError"],
)
def test_fallback_refuses_a_class_whose_first_c_class_is_not_its_layout(obj, msg):
    # The instances are laid out as their ``__base__``, e.g. ``dict``, not as
    # the C class whose ``__new__`` loading would call, e.g. ``tzinfo``, which
    # refuses to create a ``dict``; the object is refused, even where that
    # ``__new__`` happens to work, as for a ``list``. The fields of an
    # ``OSError`` would be lost.
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(obj)


def test_c_base_of_a_class_with_the_flags_of_a_python_class():
    # Some Cython classes, e.g. ``pandas.Interval`` with pandas 3, have the
    # flags of a class written in Python, and are found by their size.
    from skops.io._general import _adds_c_fields, _c_base, _defined_in_python

    pd = pytest.importorskip("pandas")
    assert _c_base(pd.Interval) is not None
    if _defined_in_python(pd.Interval):
        assert _adds_c_fields(pd.Interval)

    class Slotted:
        __slots__ = ("a", "b", "__dict__", "__weakref__")

    class Plain(Slotted):
        pass

    for cls in (Slotted, Plain, FixedOffsetReduceRaises, TzinfoAndList):
        assert not _adds_c_fields(cls)


class KDTreeWithAttributes(KDTree):
    # the usual pattern to pickle the attributes of a subclass of a C class
    def __getstate__(self):
        return (super().__getstate__(), vars(self))

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.__dict__.update(state[1])

    def __reduce__(self):
        return (_make_nothing, ())


class RandomReducingToFactory(random.Random):
    def __reduce__(self):
        return (_make_nothing, ())


def test_fallback_keeps_a_c_base_saved_by_state_methods_of_a_subclass():
    X = np.arange(12.0).reshape(6, 2)
    obj = KDTreeWithAttributes(X)
    obj.label = "trees"
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert loaded_obj.label == "trees"
    np.testing.assert_array_equal(loaded_obj.query(X[:2])[1], obj.query(X[:2])[1])

    rng = RandomReducingToFactory(0)
    data = dumps(rng)
    loaded_rng = loads(data, trusted=get_untrusted_types(data=data))
    assert loaded_rng.random() == rng.random()


class FixedOffsetReduceRaises(tzinfo):
    # like ``pytz.FixedOffset``: ``tzinfo`` is compared by identity and has no
    # fields of its own
    __reduce_ex__ = _raise_type_error

    def __init__(self, minutes):
        self.minutes = minutes


def test_fallback_keeps_a_tzinfo_subclass():
    data = dumps(FixedOffsetReduceRaises(90))
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is FixedOffsetReduceRaises
    assert loaded_obj.minutes == 90


def test_fallback_refuses_an_exception_with_its_own_new():
    with pytest.raises(UnsupportedTypeException, match="arguments of ValueError"):
        dumps(ErrorWithOwnNew("boom"))


class OneFieldNamedTupleReduceRaises(NamedTuple):
    a: object

    __reduce_ex__ = _raise_type_error  # type: ignore[assignment]


def test_one_field_named_tuple_without_usable_reduce_keeps_its_value():
    # A NumPy value, which ``==`` with a list of it broadcasts, still gets the
    # named tuple's one argument per field, not the list of its items.
    obj = OneFieldNamedTupleReduceRaises(np.int64(5))
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is OneFieldNamedTupleReduceRaises
    assert type(loaded_obj.a) is np.int64
    assert loaded_obj.a == 5


class CountsNew(list):
    calls = 0

    def __new__(cls, *args, **kwargs):
        cls.calls += 1
        return super().__new__(cls)

    __reduce_ex__ = _raise_type_error


def test_fallback_calls_nothing_of_the_class_when_saving():
    obj = CountsNew([1, 2])
    CountsNew.calls = 0
    data = dumps(obj)
    assert CountsNew.calls == 0
    assert obj == [1, 2]
    loaded_obj = loads(data, trusted=[CountsNew])
    assert loaded_obj == [1, 2]


class NamespaceReduceRaises(types.SimpleNamespace):
    __reduce_ex__ = _raise_type_error


class FloatReduceRaisesForNan(float):
    __reduce_ex__ = _raise_type_error


class ListWithOwnIter(list):
    __reduce_ex__ = _raise_type_error

    def __iter__(self):
        return iter([0] * len(self))


class DictWithOwnItems(dict):
    __reduce_ex__ = _raise_type_error

    def items(self):  # pyrefly: ignore[bad-override]
        return [("fake", 0)]


class LRUCache(OrderedDict):
    # its ``__setitem__`` needs ``maxsize``, which is set after the items
    def __init__(self, maxsize=3):
        super().__init__()
        self.maxsize = maxsize

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if len(self) > self.maxsize:
            self.popitem(last=False)


class CountingDict(dict):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __setitem__(self, key, value):
        self.calls += 1
        super().__setitem__(key, value)


class CountingList(list):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def extend(self, items):
        self.calls += 1
        super().extend(items)


class _Box:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return type(other) is _Box and other.value == self.value


class BoxingDict(dict):
    # stores its values boxed, and shows them unboxed
    def __setitem__(self, key, value):
        super().__setitem__(key, _Box(value))

    def items(self):  # pyrefly: ignore[bad-override]
        return [(key, value.value) for key, value in dict.items(self)]


class BoxingOrderedDict(OrderedDict):
    def __setitem__(self, key, value):
        super().__setitem__(key, _Box(value))

    def items(self):  # pyrefly: ignore[bad-override]
        return [(key, value.value) for key, value in OrderedDict.items(self)]


class BoxingCounter(Counter):
    # ``Counter`` defines its reduce in Python, which is not used for it
    def __setitem__(self, key, value):
        super().__setitem__(key, _Box(value))  # pyrefly: ignore[bad-argument-type]

    def items(self):  # pyrefly: ignore[bad-override]
        return [
            (key, value.value)  # pyrefly: ignore[missing-attribute]
            for key, value in dict.items(self)
        ]


class HidingSet(set):
    # its own reduce is not used for a set, whose items are read as stored
    def __reduce__(self):
        return (type(self), (list(self),))

    def __iter__(self):
        return (item for item in set.__iter__(self) if not str(item).startswith("_"))


class BoxingList(list):
    def append(self, value):
        super().append(_Box(value))

    def extend(self, values):
        super().extend(_Box(value) for value in values)

    def __iter__(self):
        return (value.value for value in list.__iter__(self))


@pytest.mark.parametrize(
    "cls", [BoxingDict, BoxingOrderedDict, BoxingCounter, BoxingList, HidingSet]
)
def test_items_are_saved_as_they_are_stored(cls):
    # Items are read with the same methods of the C base which put them back,
    # not with the overrides of the class.
    obj = cls()
    if isinstance(obj, set):
        obj.update(["a", "_b"])
        data = dumps(obj)
        loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
        assert set(set.__iter__(loaded_obj)) == {"a", "_b"}
        return
    if isinstance(obj, list):
        obj.extend([1, 2])
        stored = list(list.__iter__(obj))
    else:
        obj["a"] = 1
        stored = list(dict.items(obj))
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    if isinstance(loaded_obj, list):
        assert list(list.__iter__(loaded_obj)) == stored
    else:
        assert list(dict.items(loaded_obj)) == stored


class CountingDictCallingItsClass(dict):
    # its reduce calls the class, whose ``__init__`` runs, so its own
    # ``__setitem__`` puts the items back, as with pickle
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __setitem__(self, key, value):
        self.calls += 1
        super().__setitem__(key, value)

    def __reduce__(self):
        return (type(self), (), None, None, iter(self.items()))


class ListKeepingItsItemsInItsState(list):
    # its own reduce gives no items, and its state puts them back
    def __reduce_ex__(self, protocol):
        return (_NEWOBJ, (type(self),), list(self), iter(()))

    def __setstate__(self, state):
        self.extend(state)


class ListReducingToReversedItems(list):
    def __reduce_ex__(self, protocol):
        return (_NEWOBJ, (type(self),), None, iter(self[::-1]))


class DictReducingToOtherItems(dict):
    def __reduce_ex__(self, protocol):
        items = [(key, value + 1) for key, value in dict.items(self)]
        return (_NEWOBJ, (type(self),), None, None, iter(items))


def test_items_given_by_an_own_reduce_are_kept_or_refused():
    obj = ListKeepingItsItemsInItsState([1, 2])
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert list(loaded_obj) == [1, 2]

    for obj in (DictReducingToOtherItems(a=1), ListReducingToReversedItems([[], {}])):
        with pytest.raises(UnsupportedTypeException, match="items they do not store"):
            dumps(obj)


def test_items_of_an_object_created_by_its_class_use_its_own_methods():
    obj = CountingDictCallingItsClass()
    obj["a"], obj["b"] = 1, 2
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert dict(loaded_obj) == {"a": 1, "b": 2}
    assert loaded_obj.calls == 2


def test_items_are_put_back_without_overridden_methods():
    # The items are set with the methods of the C base, so the overrides do not
    # run on an instance without its attributes, and the items are kept as
    # they were stored.
    cache = LRUCache()
    cache["a"], cache["b"] = 1, 2
    counting_dict = CountingDict()
    counting_dict["a"] = 1
    counting_list = CountingList()
    counting_list.extend([1, 2])
    for obj in (cache, counting_dict, counting_list):
        data = dumps(obj)
        loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
        assert type(loaded_obj) is type(obj)
        assert list(loaded_obj) == list(obj)
        assert vars(loaded_obj) == vars(obj)

    data = dumps(cache)
    loaded_cache = loads(data, trusted=get_untrusted_types(data=data))
    assert list(loaded_cache.items()) == list(cache.items())
    loaded_cache["c"], loaded_cache["d"] = 3, 4
    assert list(loaded_cache) == ["b", "c", "d"]


class OrderedDictReduceRaises(OrderedDict):
    __reduce_ex__ = _raise_type_error


def _moved_ordered_dict():
    obj = OrderedDictReduceRaises(a=1, b=2)
    obj.move_to_end("a")
    return obj


@pytest.mark.parametrize(
    "obj, check",
    [
        (NamespaceReduceRaises(x=1), lambda r: vars(r) == {"x": 1}),
        (FloatReduceRaisesForNan("nan"), lambda r: np.isnan(r)),
        (ListWithOwnIter([1, 2]), lambda r: list(list.__iter__(r)) == [1, 2]),
        (DictWithOwnItems(a=1), lambda r: dict(dict.items(r)) == {"a": 1}),
        (
            _moved_ordered_dict(),
            lambda r: list(OrderedDict.items(r)) == [("b", 2), ("a", 1)],
        ),
    ],
    ids=[
        "SimpleNamespace",
        "float-nan",
        "list-own-iter",
        "dict-own-items",
        "OrderedDict-order",
    ],
)
def test_fallback_keeps_the_data_of_the_c_base(obj, check):
    # The data is read with the methods of the built-in the class derives
    # from; a ``SimpleNamespace`` keeps its data in its ``__dict__``.
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is type(obj)
    assert check(loaded_obj)


@pytest.mark.parametrize(
    "obj, change",
    [
        ({"a": 1}, {"state": JSON_ONE}),
        ({"a": 1}, {"listitems": [JSON_ONE]}),
        ({"a": 1}, {"call": "type"}),
        ([1], {"state": JSON_ONE}),
        ([1], {"dictitems": [[JSON_ONE, JSON_ONE]]}),
        ({1}, {"dictitems": [[JSON_ONE, JSON_ONE]]}),
        ((1,), {"listitems": [JSON_ONE]}),
        ((1,), {"state": JSON_ONE}),
        ((1,), {"call": "new"}),
        (slice(1, 2), {"listitems": [JSON_ONE]}),
        (OrderedDict(a=1), {"listitems": [JSON_ONE]}),
        (defaultdict(list), {"call": "new"}),
        (defaultdict(list), {"state": JSON_ONE}),
    ],
    ids=lambda x: json.dumps(x, default=str)[:40] if isinstance(x, dict) else None,
)
def test_containers_trusted_by_default_only_with_the_items_they_are_saved_with(
    obj, change
):
    # Items or state a built-in container is never saved with, or another call,
    # would fail with an error from the container itself when loading, or load
    # something else; such a file needs the type to be trusted explicitly.
    schema = _schema_of(dumps(obj))
    schema.update(change)
    name = f"{get_module(type(obj))}.{type(obj).__name__}"
    assert get_untrusted_types(data=_file_of(schema)) == [name]


def test_ordered_dict_with_attributes_trusted_by_default():
    obj = OrderedDict(a=1)
    setattr(obj, "x", 2)
    data = dumps(obj)
    assert get_untrusted_types(data=data) == []
    loaded_obj = loads(data)
    assert loaded_obj == obj
    assert getattr(loaded_obj, "x") == 2


class DefaultDictNoArgs(defaultdict):
    def __init__(self):
        super().__init__(list)


class DefaultDictOtherArgs(defaultdict):
    def __init__(self, name, size):
        super().__init__(int)
        self.name = name
        self.size = size


class OrderedDictWithDefaults(OrderedDict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setdefault("default", 0)


class OrderedDictWithName(OrderedDict):
    def __init__(self, name):
        super().__init__()
        self.name = name


class CounterWithName(Counter):
    def __init__(self, name):
        super().__init__()
        self.name = name


def _dict_subclasses():
    dd0 = DefaultDictNoArgs()
    dd0["a"].append(1)
    dd2 = DefaultDictOtherArgs("n", 3)
    dd2["b"] += 2
    od = OrderedDictWithDefaults(x=1)
    od.move_to_end("default")
    odn = OrderedDictWithName("n")
    odn["z"] = 1
    odn["a"] = 2
    counter = CounterWithName("n")
    counter.update("aab")
    return [dd0, dd2, od, odn, counter]


@pytest.mark.parametrize("obj", _dict_subclasses(), ids=lambda obj: type(obj).__name__)
def test_dict_subclass_with_its_own_constructor(obj):
    # Subclasses of OrderedDict, Counter and defaultdict are created with
    # ``__new__`` and filled in place, like any other dict subclass, so a
    # constructor of their own is not called, and their order, attributes and
    # default factory are kept.
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert list(loaded_obj.items()) == list(obj.items())
    assert loaded_obj.__dict__ == obj.__dict__
    if isinstance(obj, defaultdict):
        assert loaded_obj.default_factory is obj.default_factory


class DefaultDictWithSlots(defaultdict):
    __slots__ = ("tag",)
    tag: str


def test_defaultdict_subclass_with_slots_keeps_its_factory():
    obj = DefaultDictWithSlots(list)
    obj.tag = "t"
    obj["a"].append(1)
    loaded_obj = loads(dumps(obj), trusted=[DefaultDictWithSlots])
    assert loaded_obj.default_factory is list
    assert loaded_obj == obj
    if sys.version_info >= (3, 11):
        # slot values are only saved from Python 3.11, as by pickle
        assert loaded_obj.tag == "t"


@pytest.mark.parametrize("content", [5, [1], None, {"a": 1}])
def test_json_node_content_must_be_a_str(content):
    schema = _schema_of(dumps({"key": 1}))
    schema["dictitems"][0][0]["content"] = content
    data = _file_of(schema)
    msg = "Expected a str as the content of a JSON node"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


@pytest.mark.parametrize(
    "obj, msg",
    [
        (..., "cannot be found as builtins.ellipsis"),
        (NotImplemented, "cannot be found as builtins.NotImplementedType"),
        (array.array("d", [1.0]), "the data of array they hold cannot be saved"),
        (re.compile("a+"), "the data of Pattern they hold cannot be saved"),
    ],
    ids=["Ellipsis", "NotImplemented", "array", "Pattern"],
)
def test_objects_which_cannot_be_loaded_are_refused(obj, msg):
    # These used to be saved, and then failed to load.
    with pytest.raises(UnsupportedTypeException, match=msg):
        dumps(obj)


class BytesSubclass(bytes):
    pass


class BytearraySubclass(bytearray):
    pass


class BytearrayWithRaisingReduce(bytearray):
    # saved by the fallback, which has to keep the bytes, read with the
    # methods of ``bytearray``
    def __reduce_ex__(self, protocol):
        raise TypeError("not picklable")

    def __iter__(self):
        return iter(b"\x00" * len(self))


@pytest.mark.parametrize(
    "obj",
    [
        BytesSubclass(b"ab"),
        BytearraySubclass(b"ab"),
        BytearrayWithRaisingReduce(b"ab"),
    ],
    ids=["bytes", "bytearray", "bytearray-raising-reduce"],
)
def test_bytes_subclass_keeps_its_type_and_attributes(obj):
    obj.x = 1
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.__dict__ == {"x": 1}


class DefaultDictWithState(defaultdict):
    tag: str

    def __getstate__(self):
        return {"tag": self.tag}

    def __setstate__(self, state):
        self.tag = state["tag"]


class DefaultDictWithTupleState(defaultdict):
    a: int
    b: int

    def __getstate__(self):
        return (self.a, self.b)

    def __setstate__(self, state):
        self.a, self.b = state


class DefaultDictWithSetState(defaultdict):
    def __setstate__(self, state):
        self.__dict__.update(state)


def _defaultdicts_with_their_own_state():
    with_state = DefaultDictWithState(list)
    with_state.tag = "t"
    with_tuple_state = DefaultDictWithTupleState(list)
    with_tuple_state.a, with_tuple_state.b = 1, 2
    with_set_state = DefaultDictWithSetState(list)
    setattr(with_set_state, "x", 1)
    for obj in (with_state, with_tuple_state, with_set_state):
        obj["a"].append(1)
    return [with_state, with_tuple_state, with_set_state]


@pytest.mark.parametrize(
    "obj", _defaultdicts_with_their_own_state(), ids=lambda obj: type(obj).__name__
)
def test_defaultdict_subclass_with_its_own_state(obj):
    # Its ``__setstate__`` gets the state its ``__getstate__`` gave, and the
    # default factory is passed to its constructor, as pickle does.
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.default_factory is list
    assert loaded_obj.__dict__ == obj.__dict__


@pytest.mark.parametrize(
    "obj",
    [
        np.bytes_(b"ab"),
        {"key": np.array([b"k"])[0]},
        {np.bytes_(b"k"): 1},
    ],
    ids=["scalar", "dict value", "dict key"],
)
def test_numpy_bytes_scalar(obj):
    # ``np.bytes_`` derives from ``bytes``; it is saved as a NumPy scalar
    data = dumps(obj)
    assert get_untrusted_types(data=data) == []
    loaded_obj = loads(data)
    assert loaded_obj == obj
    if isinstance(obj, dict):
        assert [type(key) for key in loaded_obj] == [type(key) for key in obj]
        loaded_obj = list(loaded_obj.values())[0]
        obj = list(obj.values())[0]
    assert type(loaded_obj) is type(obj)


class DefaultDictWithStateAndArgs(defaultdict):
    def __init__(self, name, size):
        super().__init__(list)
        self.name, self.size = name, size

    def __getstate__(self):
        return {"name": self.name, "size": self.size}

    def __setstate__(self, state):
        self.__dict__.update(state)


class DefaultDictNoArgs2(defaultdict):
    tag: str

    def __init__(self):
        super().__init__(list)

    def __getstate__(self):
        return {"tag": self.tag}

    def __setstate__(self, state):
        self.tag = state["tag"]


class DefaultDictNamed(defaultdict):
    def __init__(self, name):
        super().__init__(int)
        self.name = name.upper()

    def __setstate__(self, state):
        self.__dict__.update(state)


class DefaultDictNoFactory(defaultdict):
    def __init__(self, factory):
        super().__init__(factory)

    def __setstate__(self, state):
        self.__dict__.update(state)


class DefaultDictOwnNew(defaultdict):
    def __new__(cls):
        return super().__new__(cls)

    def __init__(self):
        super().__init__(list)


class DefaultDictTupleState(defaultdict):
    def __getstate__(self):
        return ("x", {"k": 1})

    def __setstate__(self, state):
        self.got = state


def _defaultdicts_with_any_constructor():
    with_args = DefaultDictWithStateAndArgs("n", 3)
    no_args = DefaultDictNoArgs2()
    no_args.tag = "t"
    named = DefaultDictNamed("n")
    no_factory = DefaultDictNoFactory(None)
    setattr(no_factory, "x", 1)
    own_new = DefaultDictOwnNew()
    tuple_state = DefaultDictTupleState(list)
    tuple_state.got = ("x", {"k": 1})
    objs = [with_args, no_args, named, no_factory, own_new, tuple_state]
    for obj in objs:
        obj["a"] = [1]
    return objs


@pytest.mark.parametrize(
    "obj", _defaultdicts_with_any_constructor(), ids=lambda obj: type(obj).__name__
)
def test_defaultdict_subclass_with_any_constructor_and_state(obj):
    # A defaultdict subclass is created with ``__new__`` and gets its default
    # factory from ``defaultdict.__init__``, so its own constructor, whatever
    # it takes, is not called, and its own ``__setstate__`` gets its state.
    loaded_obj = loads(dumps(obj), trusted=[type(obj)])
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    assert loaded_obj.default_factory is obj.default_factory
    assert loaded_obj.__dict__ == obj.__dict__


@pytest.mark.parametrize(
    "change", [{"args": [JSON_ONE, JSON_ONE]}, {"kwargs": {"x": JSON_ONE}}]
)
def test_defaultdict_subclass_with_more_arguments_is_rejected(change):
    # ``defaultdict.__init__`` would take more arguments as items
    obj = DefaultDictNoArgs2()
    obj.tag = "t"
    schema = _schema_of(dumps(obj))
    assert schema["call"] == "defaultdict"
    schema.update(change)
    with pytest.raises(ValueError, match="at most the default factory"):
        get_untrusted_types(data=_file_of(schema))


def test_defaultdict_subclass_with_a_factory_which_is_not_callable():
    obj = DefaultDictNoArgs2()
    obj.tag = "t"
    schema = _schema_of(dumps(obj))
    schema["args"] = [JSON_ONE]
    with pytest.raises(TypeError, match="callable"):
        loads(_file_of(schema), trusted=[DefaultDictNoArgs2])


class _DictOwner:
    def __init__(self):
        self.d = defaultdict(self.make)

    def make(self):
        return len(self.d)


class DefaultDictWithItsOwnMethod(defaultdict):
    def __init__(self):
        super().__init__(self.make)

    def make(self):
        return len(self)


def _defaultdicts_whose_factory_refers_back():
    owned = _DictOwner().d
    owned["a"]
    with_partial = defaultdict()
    with_partial.default_factory = partial(len, with_partial)
    with_partial["a"]
    own_method = DefaultDictWithItsOwnMethod()
    own_method["a"]
    return [owned, with_partial, own_method]


@pytest.mark.parametrize(
    "obj",
    _defaultdicts_whose_factory_refers_back(),
    ids=["owner-method", "partial", "own-method"],
)
def test_defaultdict_whose_factory_refers_back_to_it(obj):
    # The defaultdict is created before its default factory, which can then
    # refer back to it, as with pickle.
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is type(obj)
    assert loaded_obj == obj
    # the factory refers to the loaded dict, not to a copy, so each missing
    # key sees the one added before it
    assert loaded_obj["b"] == 1
    assert loaded_obj["c"] == 2


class DefaultDictHidingItsFactory(defaultdict):
    @property
    def default_factory(self):  # pyrefly: ignore[bad-override]
        return list


def test_defaultdict_subclass_hiding_its_factory():
    # The built-in factory is saved, as pickle does, not the hiding attribute.
    obj = DefaultDictHidingItsFactory()
    obj["a"] = 1
    loaded_obj = loads(dumps(obj), trusted=[DefaultDictHidingItsFactory])
    assert loaded_obj == obj
    assert getattr(defaultdict, "default_factory").__get__(loaded_obj) is None
    with pytest.raises(KeyError):
        loaded_obj["missing"]


def _rebuild_defaultdict(cls, items):
    obj = cls()
    obj.update(items)
    return obj


class DefaultDictReducingToFunction(defaultdict):
    def __init__(self):
        super().__init__(list)

    def __reduce__(self):
        return _rebuild_defaultdict, (type(self), dict(self))


def test_defaultdict_subclass_reducing_to_another_callable_keeps_its_factory():
    obj = DefaultDictReducingToFunction()
    obj["a"].append(1)
    loaded_obj = loads(dumps(obj), trusted=[DefaultDictReducingToFunction])
    assert loaded_obj == obj
    assert loaded_obj.default_factory is list


class DefaultDictWithNewArgs(defaultdict):
    tag: object

    def __new__(cls, tag, **kwargs):
        obj = super().__new__(cls)
        obj.tag = tag
        return obj

    def __init__(self, tag, **kwargs):
        super().__init__()

    def __reduce__(self):
        # pickle's own form for an object created with ``__new__`` arguments
        return (
            getattr(copyreg, "__newobj__"),
            (type(self), self.tag),
            None,
            None,
            iter(self.items()),
        )


class DefaultDictWithNewKwargs(DefaultDictWithNewArgs):
    def __reduce_ex__(self, protocol):
        return (
            getattr(copyreg, "__newobj_ex__"),
            (type(self), (self.tag,), {"flag": True}),
            None,
            None,
            iter(self.items()),
        )


@pytest.mark.parametrize("tag", ["t", dict])
@pytest.mark.parametrize("cls", [DefaultDictWithNewArgs, DefaultDictWithNewKwargs])
def test_defaultdict_subclass_created_with_new_arguments(cls, tag):
    # The arguments are given to ``__new__``, as pickle does, and not taken
    # for the default factory.
    obj = cls(tag)
    obj["a"] = 1
    data = dumps(obj)
    loaded_obj = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded_obj) is cls
    assert loaded_obj == obj
    assert loaded_obj.tag == tag
    assert type(loaded_obj.tag) is type(tag)
    assert loaded_obj.default_factory is None


def test_call_defaultdict_of_another_type_is_rejected():
    schema = _schema_of(dumps({"a": 1}))
    schema["call"] = "defaultdict"
    with pytest.raises(ValueError, match="Expected a defaultdict for the call"):
        loads(_file_of(schema), trusted=[dict])


def test_struct_sequence():
    # it reduces to a call of its class with two arguments, which its text
    # signature does not show
    obj = os.stat_result(range(10))
    loaded_obj = loads(dumps(obj), trusted=[os.stat_result])
    assert loaded_obj == obj
    assert type(loaded_obj) is os.stat_result


def _consume_nodes(nodes, *args, **kwargs) -> None:
    # ``visualize`` creates the nodes as they are consumed
    list(nodes)


@pytest.mark.parametrize(
    "content",
    ["{not json", "[" * 100_000 + "]" * 100_000],
    ids=["invalid", "nested"],
)
def test_visualize_dict_key_which_is_not_json(content):
    schema = _schema_of(dumps({"key": 1}))
    schema["dictitems"][0][0]["content"] = content
    # shown like a key of another type, not raised
    visualize(_file_of(schema), sink=_consume_nodes)


class DefaultDictSized(defaultdict):
    def __init__(self, size):
        super().__init__(list)
        self.size = size

    def __reduce__(self):
        return type(self), (self.size,), None, None, iter(self.items())


class DefaultDictSizedEx(DefaultDictSized):
    def __reduce_ex__(self, protocol):
        return self.__reduce__()


@pytest.mark.parametrize("cls", [DefaultDictSized, DefaultDictSizedEx])
def test_defaultdict_subclass_with_its_own_reduce(cls):
    # Its own reduce value is used, as for any other object.
    obj = cls(3)
    obj["a"].append(1)
    loaded_obj = loads(dumps(obj), trusted=[cls])
    assert type(loaded_obj) is cls
    assert loaded_obj == obj
    assert loaded_obj.size == 3
    assert loaded_obj.default_factory is list
