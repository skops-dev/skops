"""Tests for skops.io.visualize"""

import io
import json
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pytest
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import skops.io as sio
from skops.io import get_untrusted_types
from skops.io.tests._utils import dumps_v2


def get_Tree_str(tree):
    """Get the string representation of a tree in Rich's markup syntax."""
    from rich.console import Console
    from rich.text import Text

    # force the color system to check that we have the right colors across
    # platforms and terminals
    console = Console(force_terminal=True, color_system="truecolor")
    with console.capture() as capture:
        console.print(tree)
    text = Text.from_ansi(capture.get())
    return text.markup


class TestVisualizeTree:
    @pytest.fixture
    def simple(self):
        return MinMaxScaler(feature_range=(-555, 123))

    @pytest.fixture
    def pipeline(self):
        def unsafe_function(x):
            return x

        # fmt: off
        pipeline = Pipeline([
            ("features", FeatureUnion([
                ("scaler", StandardScaler()),
                ("scaled-poly", Pipeline([
                    ("polys", FeatureUnion([
                        ("poly1", PolynomialFeatures()),
                        ("poly2", PolynomialFeatures(degree=3, include_bias=False))
                    ])),
                    ("square-root", FunctionTransformer(unsafe_function)),
                    ("scale", MinMaxScaler()),
                ])),
            ])),
            ("clf", LogisticRegression(random_state=0, solver="saga")),
        ]).fit([[0, 1], [2, 3], [4, 5]], [0, 1, 2])
        # fmt: on
        return pipeline

    @pytest.mark.parametrize("show", ["all", "trusted", "untrusted"])
    def test_print_simple(self, simple, show, capsys):
        file = sio.dumps(simple)
        sio.visualize(file, show=show)

        # Output is the same for "all" and "trusted" because all nodes are
        # trusted. Colors are not recorded by capsys.
        expected = [
            "root: sklearn.preprocessing._data.MinMaxScaler",
            "└── attrs: builtins.dict",
            "    ├── feature_range: builtins.tuple",
            "    │   ├── content: json-type(-555)",
            "    │   └── content: json-type(123)",
            "    ├── copy: json-type(true)",
            "    ├── clip: json-type(false)",
            '    └── _sklearn_version: json-type("{}")'.format(sklearn.__version__),
        ]
        if show == "untrusted":
            # since no untrusted, only show root
            expected = expected[:1]

        stdout, _ = capsys.readouterr()
        assert stdout.strip() == "\n".join(expected)

    def test_print_pipeline(self, pipeline, capsys):
        file = sio.dumps(pipeline)
        sio.visualize(file)

        # no point in checking the whole output with > 120 lines
        expected_start = [
            "root: sklearn.pipeline.Pipeline",
            "└── attrs: builtins.dict",
            "    ├── steps: builtins.list",
            "    │   ├── content: builtins.tuple",
            '    │   │   ├── content: json-type("features")',
        ]
        expected_end = [
            "    ├── memory: json-type(null)",
            "    ├── verbose: json-type(false)",
            '    └── _sklearn_version: json-type("{}")'.format(sklearn.__version__),
        ]

        stdout, _ = capsys.readouterr()
        assert stdout.startswith("\n".join(expected_start))
        assert stdout.rstrip().endswith("\n".join(expected_end))

    def test_unsafe_nodes(self, pipeline):
        file = sio.dumps(pipeline)
        nodes = []

        def sink(nodes_iter, *args, **kwargs):
            nodes.extend(nodes_iter)

        sio.visualize(file, sink=sink)
        nodes_self_unsafe = [node for node in nodes if not node.is_self_safe]
        nodes_unsafe = [node for node in nodes if not node.is_safe]

        assert len(nodes_self_unsafe) == 1
        assert nodes_self_unsafe[0].val == "test_visualize.unsafe_function"

        # it's not easy to test the number of indirectly unsafe nodes, because
        # it will depend on the nesting structure; we can only be sure that it's
        # more than 2, and one of them should be the FunctionTransformer
        assert len(nodes_unsafe) > 2
        assert any("FunctionTransformer" in node.val for node in nodes_unsafe)

    def test_all_nodes_trusted(self, pipeline, capsys):
        # The pipeline contains untrusted type(s), so we have to pass extra
        # trusted types
        file = sio.dumps(pipeline)
        sio.visualize(file, show="untrusted", trusted=get_untrusted_types(data=file))
        expected = "root: sklearn.pipeline.Pipeline"
        stdout, _ = capsys.readouterr()
        assert stdout.strip() == expected

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"use_colors": False},
            {"tag_unsafe": "<careful>", "color_unsafe": "blue"},
        ],
    )
    def test_custom_print_config_passed_to_sink(self, simple, kwargs):
        # check that arguments are passed to sink
        def my_sink(nodes_iter, show, **sink_kwargs):
            for key, val in kwargs.items():
                assert sink_kwargs[key] == val

        file = sio.dumps(simple)
        sio.visualize(file, sink=my_sink, **kwargs)

    def test_custom_tags(self, simple, capsys):
        class UnsafeType:
            pass

        simple.copy = UnsafeType

        file = sio.dumps(simple)
        sio.visualize(file, tag_safe="NICE", tag_unsafe="OHNO")
        expected = [
            "root: sklearn.preprocessing._data.MinMaxScaler NICE",
            "└── attrs: builtins.dict NICE",
            "    ├── feature_range: builtins.tuple NICE",
            "    │   ├── content: json-type(-555) NICE",
            "    │   └── content: json-type(123) NICE",
            "    ├── copy: test_visualize.UnsafeType OHNO",
            "    ├── clip: json-type(false) NICE",
            '    └── _sklearn_version: json-type("{}") NICE'.format(
                sklearn.__version__
            ),
        ]

        stdout, _ = capsys.readouterr()
        assert stdout.strip() == "\n".join(expected)

    def test_custom_colors(self, simple):
        # test that custom colors are used in node representation, requires rich
        # to work
        pytest.importorskip("rich")

        class UnsafeType:
            pass

        simple.copy = UnsafeType
        file = sio.dumps(simple)

        # Colors are not recorded by capsys, so we cannot use it and must mock
        # printing
        mock_print = Mock()
        with patch("rich.console.Console.print", mock_print):
            sio.visualize(
                file,
                color_safe="black",
                color_unsafe="cyan",
                color_child_unsafe="orange3",
            )

        mock_print.assert_called()

        calls = mock_print.call_args_list
        tree_repr = get_Tree_str(calls[0].args[0])
        # The root node is indirectly unsafe through child
        # orange3 is color(172)
        assert "root: [color(172)]sklearn.preprocessing._data.MinMaxScaler" in tree_repr
        # 'feature_range' is safe
        # black is color(0)
        assert "feature_range: [color(0)]builtins.tuple" in tree_repr
        # 'copy' is unsafe
        # cyan is color(6)
        assert "copy: [color(6)]test_visualize.UnsafeType [UNSAFE]" in tree_repr

    @pytest.mark.usefixtures("rich_not_installed")
    def test_no_colors_if_rich_not_installed(self, simple):
        # this test is similar to the previous one, except that we test that the
        # colors are *not* used if rich is not installed
        file = sio.dumps(simple)

        # don't use capsys, because it wouldn't capture the colors, thus need to
        # use mock
        mock_print = Mock()
        with patch("builtins.print", mock_print):
            sio.visualize(
                file,
                color_safe="black",
                color_unsafe="cyan",
                color_child_unsafe="orange3",
            )
        mock_print.assert_called()

        # check that none of the colors are being used
        for call in mock_print.call_args_list:
            # check for the color markers
            assert "[color(" not in call.args[0]

    def test_no_colors_if_use_colors_false(self, simple):
        # this test is similar to the previous one, except that we test that the
        # colors are *not* used, even if rich is installed, when passing
        # use_colors=False
        file = sio.dumps(simple)

        # don't use capsys, because it wouldn't capture the colors, thus need to
        # use mock
        mock_print = Mock()
        with patch("rich.console.Console.print", mock_print):
            sio.visualize(
                file,
                color_safe="black",
                color_unsafe="cyan",
                color_child_unsafe="orange3",
                use_colors=False,
            )
        mock_print.assert_called()

        # check that none of the colors are being used
        colors = ("black", "cyan", "orange3")
        for call in mock_print.call_args_list:
            for color in colors:
                assert color not in get_Tree_str(call.args[0])

    def test_from_file(self, simple, tmp_path, capsys):
        f_name = tmp_path / "estimator.skops"
        sio.dump(simple, f_name)
        sio.visualize(f_name)

        expected = [
            "root: sklearn.preprocessing._data.MinMaxScaler",
            "└── attrs: builtins.dict",
            "    ├── feature_range: builtins.tuple",
            "    │   ├── content: json-type(-555)",
            "    │   └── content: json-type(123)",
            "    ├── copy: json-type(true)",
            "    ├── clip: json-type(false)",
            '    └── _sklearn_version: json-type("{}")'.format(sklearn.__version__),
        ]
        stdout, _ = capsys.readouterr()
        assert stdout.strip() == "\n".join(expected)

    def test_long_bytes(self, capsys):
        obj = {
            "short_byte": b"abc",
            "long_byte": b"010203040506070809101112131415",
            "short_bytearray": bytearray(b"abc"),
            "long_bytearray": bytearray(b"010203040506070809101112131415"),
        }
        dumped = sio.dumps(obj)
        sio.visualize(dumped)

        expected = [
            "root: builtins.dict",
            "├── short_byte: b'abc'",
            "├── long_byte: b'01020304050...9101112131415'",
            "├── short_bytearray: bytearray(b'abc')",
            "└── long_bytearray: bytearray(b'01020304050...9101112131415')",
        ]
        stdout, _ = capsys.readouterr()
        assert stdout.strip() == "\n".join(expected)

    @pytest.mark.parametrize("cls", [DecisionTreeClassifier, DecisionTreeRegressor])
    def test_decision_tree(self, cls, capsys):
        # A fitted decision tree is the minimal estimator that serializes a
        # ``sklearn.tree._tree.Tree`` through ``__reduce__`` (a ``ReduceNode``),
        # so this test exists to check how ``visualize`` renders that node's
        # ``attrs`` / ``args`` / ``constructor`` sub-tree. We deliberately do
        # NOT assert the estimator's generic attributes (hyperparameters etc.):
        # those are already covered by ``test_print_simple`` /
        # ``test_print_pipeline`` and change with almost every sklearn release,
        # so pinning them here only makes the test brittle. Likewise, the
        # contents of the ``args`` tuple depend on ``Tree.__reduce__`` and have
        # changed across versions, so we assert its presence but not its shape.
        model = cls(random_state=0).fit([[0, 1], [2, 3], [4, 5]], [0, 1, 2])
        dumped = sio.dumps(model)
        sio.visualize(dumped)

        stdout, _ = capsys.readouterr()

        assert stdout.strip().startswith(
            "root: sklearn.tree._classes.{}".format(cls.__name__)
        )

        # the Tree (ReduceNode) block; ``tree_`` is always followed by
        # ``_sklearn_version``, so it renders with a ``├──`` connector.
        # ``sklearn.tree._tree.Tree`` is not trusted by default, so both the
        # node itself and its ``constructor`` child are marked unsafe.
        expected_tree_block = "\n".join(
            [
                "    ├── tree_: sklearn.tree._tree.Tree [UNSAFE]",
                "    │   ├── attrs: builtins.dict",
                "    │   │   ├── max_depth: json-type(2)",
                "    │   │   ├── node_count: json-type(5)",
                "    │   │   ├── nodes: numpy.ndarray",
                "    │   │   └── values: numpy.ndarray",
                "    │   ├── args: builtins.tuple",
            ]
        )
        assert expected_tree_block in stdout
        assert "    │   └── constructor: sklearn.tree._tree.Tree [UNSAFE]" in stdout
        assert '_sklearn_version: json-type("{}")'.format(sklearn.__version__) in stdout


def test_visualize_circular_reference(capsys):
    # A node which contains itself is shown once more, marked as such, and its
    # children are not visited again.
    obj: list[object] = [1]
    obj.append(obj)
    sio.visualize(sio.dumps(obj))

    expected = [
        "root: builtins.list",
        "├── content: json-type(1)",
        "└── content: builtins.list (circular reference)",
    ]
    stdout, _ = capsys.readouterr()
    assert stdout.strip() == "\n".join(expected)


def test_visualize_dict_entry_named_key_types(capsys):
    # Only the key types skops adds to a dict in files up to protocol 2 are
    # hidden, not an entry of the dict which is named the same.
    sio.visualize(sio.dumps({"key_types": [1]}))

    expected = [
        "root: builtins.dict",
        "└── key_types: builtins.list",
        "    └── content: json-type(1)",
    ]
    stdout, _ = capsys.readouterr()
    assert stdout.strip() == "\n".join(expected)


def test_visualize_key_types_of_old_dict_are_hidden(capsys):
    # Files up to protocol 2 hold the types of the keys of a dict next to its
    # entries; they are not shown, but an entry named the same is.
    sio.visualize(dumps_v2({1: "a", "key_types": [2]}))

    expected = [
        "root: builtins.dict",
        '├── 1: json-type("a")',
        "└── key_types: builtins.list",
        "    └── content: json-type(2)",
    ]
    stdout, _ = capsys.readouterr()
    assert stdout.strip() == "\n".join(expected)


class _MethodOwner:
    def make(self):
        return 1


def test_visualize_bound_method(capsys):
    # The name of a bound method is shown as a plain value; the method's
    # safety is reported on the node it belongs to.
    sio.visualize(sio.dumps({"f": _MethodOwner().make}), use_colors=False)

    expected = [
        "root: builtins.dict",
        f"└── f: {__name__}._MethodOwner [UNSAFE]",
        f"    ├── obj: {__name__}._MethodOwner [UNSAFE]",
        "    └── func: 'make'",
    ]
    stdout, _ = capsys.readouterr()
    assert stdout.strip() == "\n".join(expected)


def test_visualize_shows_an_untrusted_list_of_a_tuple(capsys):
    # The list a tuple is created from is hidden only when it is trusted; one
    # created another way than skops saves it is shown, marked as unsafe.
    schema = json.loads(ZipFile(io.BytesIO(sio.dumps((1, 2)))).read("schema.json"))
    schema["args"][0]["call"] = "type"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        out.writestr("schema.json", json.dumps(schema))
    data = buffer.getvalue()
    assert get_untrusted_types(data=data) == ["builtins.list"]

    sio.visualize(data, use_colors=False)
    stdout, _ = capsys.readouterr()
    assert "args: builtins.list [UNSAFE]" in stdout
