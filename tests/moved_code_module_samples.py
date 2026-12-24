"""Modules of more than one function, part of the table of ``tests/moved_code_samples.py``."""

from __future__ import annotations

from typing import Dict

from tests.moved_code_support import ModuleSample

MODULES: Dict[str, ModuleSample] = {
    "plain": ModuleSample(
        '''\
        """A module."""

        from __future__ import annotations

        import math
        from os.path import basename, join as put

        LIMIT = 3


        # why this one is as it is
        def low(x):
            return math.floor(x) + LIMIT


        def name(path):
            return basename(put(path, "end"))


        class Box:
            size = LIMIT

            def get(self):
                return low(self.size), name("a")


        def f(x):
            return low(x), Box().get()
        ''',
        ["m.f(2.5)", "m.low(1)", "m.name('b')", "m.Box.size", "m.LIMIT"],
    ),
    "optional_import": ModuleSample(
        '''\
        import sys

        try:
            import json as fast
        except ImportError:
            fast = None

        if sys.version_info >= (3, 0):
            from string import digits
        else:
            digits = None


        def dump(x):
            return fast.dumps(x) if fast is not None else None


        def head(n):
            return digits[:n]
        ''',
        ["m.dump([1])", "m.head(3)"],
    ),
    "counter_with_global": ModuleSample(
        '''\
        _N = 0
        STEP = 2


        def bump():
            global _N
            _N += STEP
            return _N


        def get():
            return _N


        def other():
            return STEP
        ''',
        ["m.bump()", "m.get()", "m.bump()", "m.get()", "m.other()"],
    ),
    "lazily_made_client": ModuleSample(
        '''\
        def client():
            global _CLIENT
            try:
                return _CLIENT
            except NameError:
                _CLIENT = ["made"]
                return _CLIENT


        def reset():
            global _CLIENT
            _CLIENT = ["again"]


        def f():
            return client()[0]
        ''',
        ["m.f()", "m.client() is m.client()", "m.reset()", "m.f()"],
    ),
    "tuple_assignment": ModuleSample(
        '''\
        def total(xs):
            return sum(xs)


        A, B = 1, 2
        [C, *REST] = 3, 4, 5


        def g():
            return A + total([B, C, *REST])


        def h():
            return B
        ''',
        ["m.g()", "m.h()", "(m.A, m.B, m.C, m.REST)"],
    ),
    "import_between_two_functions": ModuleSample(
        '''\
        def one():
            return 1


        import math


        def two():
            return math.floor(2.5) + one()


        def three():
            return math.ceil(2.5)
        ''',
        ["m.two()", "m.three()", "m.math.pi > 3"],
    ),
    "overloads": ModuleSample(
        '''\
        from typing import Union, overload


        @overload
        def f(x: int) -> int: ...
        @overload
        def f(x: str) -> str: ...
        def f(x: Union[int, str]) -> Union[int, str]:
            return x


        def g(x: int) -> int:
            return f(x)
        ''',
        ["m.f(1)", "m.g(2)", "m.f('a')"],
    ),
    "second_version": ModuleSample(
        '''\
        def step(x):
            return ["old", x]


        _old = step


        def step(x):
            return ["new", *_old(x)]


        def f(x):
            return step(x)
        ''',
        ["m.f(1)", "m.step(2)", "m._old(3)"],
    ),
    "registry": ModuleSample(
        '''\
        HANDLERS = {}
        ORDER = []


        def register(name):
            def wrap(fn):
                HANDLERS[name] = fn
                ORDER.append(name)
                return fn

            return wrap


        @register("a")
        def on_a():
            return "A"


        def between():
            return len(ORDER)


        COUNT = between()


        @register("b")
        def on_b():
            return "B" + on_a()


        def run(name):
            return HANDLERS[name](), ORDER, COUNT
        ''',
        ["m.run('a')", "m.run('b')", "m.COUNT", "sorted(m.HANDLERS)"],
    ),
    "call_at_module_level": ModuleSample(
        '''\
        def _h():
            return [1, 2]


        X = _h()


        def f():
            return X, _h()


        Y = f()


        def g():
            return Y
        ''',
        ["m.f()", "m.g()", "m.X", "m.Y"],
    ),
    "cache_above_the_functions": ModuleSample(
        '''\
        import functools

        _CACHE = {}


        def put(k, v):
            _CACHE[k] = v


        def get(k):
            return _CACHE.get(k)


        @functools.lru_cache(None)
        def slow(k):
            put("slow", k)
            return k * 2


        def f(k):
            return slow(k), slow(k), slow.cache_info().hits
        ''',
        ["m.put('a', 1)", "m.get('a')", "m.f(4)", "m.get('slow')"],
    ),
    "logger_and_name": ModuleSample(
        '''\
        import logging
        import os

        logger = logging.getLogger(__name__)
        HERE = os.path.basename(os.path.dirname(__file__))


        def warn(x):
            logger.debug("seen %s", x)
            return logger.name.count(".")


        def where():
            return __name__.split(".")[-1], len(HERE) > 3


        def f(x):
            return warn(x), where()


        if __name__ == "__main__":
            print(f(1))
        ''',
        ["m.f(1)", "m.where()", "m.logger.name.split('.')[-1]"],
    ),
    "names_of_the_module_itself": ModuleSample(
        '''\
        __all__ = ["f"]
        __version__ = "1"


        def __getattr__(name):
            if name == "late":
                return helper()
            raise AttributeError(name)


        def helper():
            return "helped"


        def f():
            return globals()["helper"]()


        def g():
            return helper()
        ''',
        ["m.f()", "m.late", "m.g()", "m.__version__"],
    ),
    "annotations_only": ModuleSample(
        '''\
        from __future__ import annotations

        from dataclasses import dataclass, fields
        from typing import TYPE_CHECKING, get_type_hints

        if TYPE_CHECKING:
            from decimal import Decimal


        class Unit:
            pass


        @dataclass
        class Item:
            unit: Unit
            size: int = 1


        def weigh(item: Item, factor: Decimal) -> Unit:
            return item.unit


        def f():
            return sorted(f.name for f in fields(Item)), get_type_hints(Item)["unit"].__name__


        def g():
            return type(weigh(Item(Unit()), 1)).__name__
        ''',
        ["m.f()", "m.g()"],
    ),
    "evaluated_annotations": ModuleSample(
        '''\
        from typing import List, NamedTuple, TypeVar

        T = TypeVar("T")


        class Point(NamedTuple):
            x: int
            y: int = 0


        def first(xs: List[T]) -> T:
            return xs[0]


        def f(p: Point) -> int:
            return first([p.x, p.y])


        def g():
            return f.__annotations__["p"].__name__, first.__annotations__["return"].__name__, f(Point(3))
        ''',
        ["m.g()", "m.Point(1)"],
    ),
    "star_import": ModuleSample(
        '''\
        from os.path import *
        from string import digits as d


        def f(p):
            return basename(p), d[0]


        def g(p):
            return splitext(p)[1]
        ''',
        ["m.f('a/b.c')", "m.g('a/b.c')"],
    ),
    "builtin_shadowed": ModuleSample(
        '''\
        def print(x):
            return "mine " + str(x)


        def f(x):
            return print(x)


        def g(x):
            return len(print(x))
        ''',
        ["m.f(1)", "m.g(1)"],
    ),
    "value_changed_below": ModuleSample(
        '''\
        SIZE = 1


        def f():
            return SIZE


        SIZE += 1
        TABLE = {}
        for i in range(3):
            TABLE[i] = f()
        del i


        def g():
            return TABLE, SIZE
        ''',
        ["m.f()", "m.g()", "hasattr(m, 'i')"],
    ),
    "statements_on_one_line": ModuleSample(
        '''\
        A = 1; B = A + 1
        def f(): return A
        def g(): return B; C = 3


        # a comment of h
        def h():
            return f() + g()
        ''',
        ["m.h()", "m.f()", "m.g()"],
    ),
    "text_with_comment_lines": ModuleSample(
        """\
        #!/usr/bin/env python
        # -*- coding: utf-8 -*-
        TEXT = '''
        # no comment
        # neither'''
        # of f
        def f():
            return TEXT


        def g():
            '''A docstring

        with a line that stands far left.'''
            return len(TEXT), g.__doc__
        """,
        ["m.f()", "m.g()"],
    ),
    "class_and_its_base": ModuleSample(
        '''\
        class Base:
            kinds = []

            def __init_subclass__(cls, **kwargs):
                super().__init_subclass__(**kwargs)
                Base.kinds.append(cls.__name__)

            def hello(self):
                return "base"


        class One(Base):
            def hello(self):
                return "one " + super().hello()


        KINDS = list(Base.kinds)


        class Two(Base):
            def hello(self):
                return "two " + super().hello()


        def f():
            return One().hello(), Two().hello(), Base.kinds, KINDS
        ''',
        ["m.f()"],
    ),
    "guard_with_a_function": ModuleSample(
        '''\
        try:
            from no_such_module_at_all import njit
        except ImportError:
            def njit(fn):
                return fn


        @njit
        def f(x):
            return x + 1


        HAVE = True
        if HAVE:
            import math


        def g(x):
            return math.floor(f(x))
        ''',
        ["m.g(1.5)", "m.f(1)"],
    ),
    "modules_of_the_package": ModuleSample(
        '''\
        from . import plain
        from .plain import base


        def one():
            return base() + 1


        from .late import two  # the module needs `one`


        def three():
            return two() + plain.base()


        def four():
            return three() + one()
        ''',
        ["m.four()", "m.three()", "m.two()"],
        {
            "plain": "def base():\n    return 10\n",
            "late": "from .core import one\n\n\ndef two():\n    return one() + 1\n",
        },
    ),
    "filled_while_loading": ModuleSample(
        '''\
        TABLE = {}


        def fill(n):
            TABLE[n] = len(TABLE)


        fill("a")


        def middle():
            return sorted(TABLE)


        fill("b")
        FIRST = middle()


        def last():
            fill("c")
            return TABLE, FIRST
        ''',
        ["m.middle()", "m.last()", "m.FIRST"],
    ),
    "names_made_by_a_loop": ModuleSample(
        '''\
        KINDS = ("a", "b")
        SIZES = {}
        for kind in KINDS:
            SIZES[kind] = len(kind)
        else:
            DONE = True

        with open(__file__, encoding="utf-8") as handle:
            HEAD = bool(handle.readline())


        def size(kind):
            return SIZES[kind]


        def f():
            return size("a"), DONE, HEAD, kind
        ''',
        ["m.f()", "m.size('b')"],
    ),
    "conditional_function": ModuleSample(
        '''\
        import os

        FLAG = bool(os.sep)
        if FLAG:

            def choose():
                return "yes"

        else:

            def choose():
                return "no"


        def f():
            return choose()


        def default(x=choose(), *, y: "int" = len(choose())):
            return x, y
        ''',
        ["m.f()", "m.default()"],
    ),
    "enum_and_exception": ModuleSample(
        '''\
        import enum


        class Kind(enum.Enum):
            A = 1
            B = 2


        class Trouble(ValueError):
            """Raised here."""


        PICKED = Kind.B


        def pick(n):
            if n > 2:
                raise Trouble(n)
            return Kind(n)


        def f(n):
            try:
                return pick(n).name, PICKED.name
            except Trouble as exc:
                return "trouble", exc.args
        ''',
        ["m.f(1)", "m.f(3)", "m.Kind.A.name"],
    ),
    "page_break": ModuleSample(
        "def one():\n    return 1\n\n\x0c\ndef two():\n    return one() + 1\n\n\x0c\ndef three():\n    return two() + 1\n",
        ["m.three()", "m.one()"],
    ),
}
