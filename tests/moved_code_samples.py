"""Small functions and modules with one construct each that is easy to get wrong when a part of them moves elsewhere (see ``tests/moved_code_support.py``)."""

from __future__ import annotations

import sys
from typing import Dict

from tests.moved_code_support import ModuleSample, Sample

FUNCTIONS: Dict[str, Sample] = {
    "plain": Sample(
        '''\
        LIMIT = 3


        def f(a, b):
            x = a + 1
            y = x * b
            if y > LIMIT:
                z = y - a
            else:
                z = 0
            return x, y, z
        ''',
        [(1, 2), (5, 7), (0, 0)],
    ),
    "counter_of_the_block_only": Sample(
        '''\
        def f(xs):
            count = 0
            log = []
            for x in xs:
                count += 1
                log.append((count, x))
            return log
        ''',
        [([5, 6, 7],), ([],)],
    ),
    "value_carried_to_the_next_pass": Sample(
        '''\
        def f(xs):
            prev = None
            out = []
            for x in xs:
                if prev is not None:
                    out.append(x - prev)
                prev = x
            else:
                out.append(prev)
            return out
        ''',
        [([5, 6, 9],), ([],)],
    ),
    "while_true": Sample(
        '''\
        def f(n):
            total = 0
            while True:
                n -= 1
                if n < 0:
                    break
                if n % 2:
                    continue
                total += n
                last = n
            print(total)
            return total, last
        ''',
        [(5,), (0,)],
    ),
    "break_out_of_else": Sample(
        '''\
        def f(rows):
            found = None
            for row in rows:
                for cell in row:
                    if cell > 3:
                        found = cell
                        break
                else:
                    continue
                break
            return found
        ''',
        [([[1, 2], [3, 4], [5]],), ([[1]],)],
    ),
    "walrus_in_a_comprehension": Sample(
        '''\
        def f(xs):
            hit = None
            ok = any((hit := x) > 3 for x in xs)
            pairs = [(last := x) for x in xs if x]
            return ok, hit, pairs
        ''',
        [([1, 5, 9],), ([0, 1],), ([],)],
    ),
    "walrus_in_a_condition": Sample(
        '''\
        def f(d):
            if (n := d.get("n")) and n > 2:
                r = n * 2
            else:
                r = -1
            return r, n
        ''',
        [({"n": 5},), ({"n": 1},), ({},)],
    ),
    "closure_over_a_rebound_name": Sample(
        '''\
        def f(n):
            get = lambda: n
            first = get()
            n = n + 1
            print(n)
            second = get()
            n = n * 2
            return first, second, get()
        ''',
        [(1,), (10,)],
    ),
    "closure_made_in_the_block": Sample(
        '''\
        def f(k):
            base = k
            add = lambda v: v + base
            one = add(1)
            base = 100
            return one, add(1)
        ''',
        [(1,)],
    ),
    "closures_made_in_a_loop": Sample(
        '''\
        def f(xs):
            fs = []
            for x in xs:
                y = x * 2
                fs.append(lambda: y)
            return [g() for g in fs]
        ''',
        [([1, 2, 3],)],
    ),
    "nonlocal_counter": Sample(
        '''\
        def f(xs):
            total = 0

            def add(v):
                nonlocal total
                total += v

            for x in xs:
                add(x)
            before = total
            total = total + 1
            add(5)
            return before, total
        ''',
        [([1, 2],), ([],)],
    ),
    "nonlocal_inside_one_block": Sample(
        '''\
        def f(xs):
            seen = 0

            def bump():
                nonlocal seen
                seen += 1
                return seen

            out = [bump() for _ in xs]
            return out
        ''',
        [([1, 2],)],
    ),
    "functions_that_call_each_other": Sample(
        '''\
        def f(n):
            def even(k):
                return True if k == 0 else odd(k - 1)

            def odd(k):
                return False if k == 0 else even(k - 1)

            a = even(n)
            b = odd(n)
            return a, b
        ''',
        [(4,), (7,)],
    ),
    "del": Sample(
        '''\
        def f(n):
            big = list(range(n))
            size = len(big)
            del big
            try:
                print(big)
            except NameError as exc:
                size += len(type(exc).__name__)
            return size
        ''',
        [(3,)],
    ),
    "del_that_nobody_minds": Sample(
        '''\
        def f(n):
            big = list(range(n))
            size = len(big)
            del big
            big = size + 1
            return big
        ''',
        [(3,)],
    ),
    "early_return_in_try_and_with": Sample(
        '''\
        import contextlib


        def f(xs):
            try:
                with contextlib.suppress(KeyError):
                    v = xs["a"]
                    if v > 3:
                        return v
                    w = xs["b"]
            finally:
                print("done")
            return w
        ''',
        [({"a": 5},), ({"a": 1, "b": 2},), ({"a": 1},), ({},)],
    ),
    "exception_in_the_middle": Sample(
        '''\
        def f(text):
            stage = "start"
            value = 0
            try:
                stage = "parse"
                value = int(text)
                stage = "divide"
                value = 10 // value
                stage = "done"
            except (ValueError, ZeroDivisionError) as exc:
                return stage, value, str(exc)
            finally:
                print(stage)
            return stage, value
        ''',
        [("5",), ("0",), ("x",)],
    ),
    "exception_in_a_loop": Sample(
        '''\
        def f(items):
            good = []
            last = None
            for item in items:
                try:
                    last = item
                    good.append(1 / item)
                except ZeroDivisionError:
                    good.append(last)
                    continue
                last = -item
            return good, last
        ''',
        [([1, 0, 2],), ([0],), ([],)],
    ),
    "name_of_a_handler": Sample(
        '''\
        def f(n):
            r = None
            try:
                r = 10 // n
            except ZeroDivisionError as e:
                r = str(e)
                print(type(e).__name__)
            return r
        ''',
        [(2,), (0,)],
    ),
    "handler_name_that_is_a_variable": Sample(
        '''\
        def f(n):
            e = 1
            try:
                r = 10 // n
            except ZeroDivisionError as e:
                r = 0
            try:
                return r, e
            except NameError:
                return "gone"
        ''',
        [(2,), (0,)],
    ),
    "try_else_finally": Sample(
        '''\
        def f(n):
            steps = []
            try:
                v = 10 // n
            except ZeroDivisionError:
                v = -1
                steps.append("handler")
            else:
                steps.append("else")
                v += 1
            finally:
                steps.append("finally")
                w = v if n else None
            return v, w, steps
        ''',
        [(2,), (0,)],
    ),
    "optional_import": Sample(
        '''\
        def f(v):
            from math import floor
            try:
                from json import dumps
            except ImportError:
                dumps = None
            import os.path
            import os.path as p
            a = floor(v)
            b = dumps(a)
            c = os.path.join("x", "y") == p.join("x", "y")
            return a, b, c
        ''',
        [(1.5,)],
    ),
    "builtin_shadowed_by_the_module": Sample(
        '''\
        from os.path import join as open


        def round(x):
            return "mine"


        def f(x):
            a = round(x)
            b = open("a", "b") == "a" + "b"
            c = len(str(a))
            return a, b, c
        ''',
        [(2.4,)],
    ),
    "optional_import_of_the_module": Sample(
        '''\
        import collections.abc
        try:
            import json as codec
        except ImportError:
            codec = None
        if True:
            from string import digits


        def f(x):
            a = codec.dumps(x)
            b = isinstance(x, collections.abc.Mapping)
            c = digits[:2]
            return a, b, c
        ''',
        [({"a": 1},), ([1],)],
    ),
    "global_counter": Sample(
        '''\
        COUNT = 0


        def f(n):
            global COUNT
            before = COUNT
            COUNT = COUNT + n
            a = COUNT
            return before, a
        ''',
        [(3,), (4,)],
    ),
    "global_changed_by_a_call": Sample(
        '''\
        STATE = 0


        def bump():
            global STATE
            STATE += 1


        def f(n):
            bump()
            a = STATE + n
            bump()
            b = STATE + n
            return a, b
        ''',
        [(3,), (4,)],
    ),
    "text_over_several_lines": Sample(
        """\
        def f(n):
            a = '''one
              two
          three'''
            if n:
                b = '''
        zero
                    deep'''
                c = f'''{n}
                   and {n + 1}
          left'''
            else:
                b = c = ""
            return a, b, c
        """,
        [(1,), (0,)],
    ),
    "bare_annotation": Sample(
        '''\
        def f(n):
            x = n
            x: int
            y: int = x + 1
            x: int
            z = x + y
            return x, y, z
        ''',
        [(5,)],
    ),
    "comprehension_variable_with_the_name_of_a_local": Sample(
        '''\
        def f(xs):
            x = 100
            squares = [x * x for x in xs]
            table = {x: y for x, y in zip(xs, squares)}
            gen = (x + v for v in xs)
            x = x + 1
            return x, squares, table, list(gen)
        ''',
        [([1, 2],), ([],)],
    ),
    "unpacking": Sample(
        '''\
        def f(pair):
            (a, b), *rest = pair
            a, b = b, a
            c = d = a
            c += len(rest)
            box = [0, 0]
            i = 0
            i, box[i] = 1, c
            return a, b, c, d, rest, box
        ''',
        [([(1, 2), 3, 4],), ([(1, 2)],)],
    ),
    "loop_over_nothing": Sample(
        '''\
        def f(xs):
            for i, x in enumerate(xs):
                seen = x
            try:
                r = (i, seen)
            except NameError as exc:
                r = type(exc).__name__
            return r
        ''',
        [([4, 5],), ([],)],
    ),
    "names_that_the_block_binds_first": Sample(
        '''\
        def f(xs):
            out = []
            for i, x in enumerate(xs):
                if i:
                    out.append(x - prev)
                prev = x
            return out
        ''',
        [([4, 5, 9],), ([],)],
    ),
    "nested_functions_that_return": Sample(
        '''\
        def f(xs):
            def keep(v):
                if v > 0:
                    return True
                return False

            kept = [x for x in xs if keep(x)]

            class Box:
                size = len(kept)

                def get(self):
                    return self.size, kept

            return Box().get()
        ''',
        [([1, -1],)],
    ),
    "class_body_with_the_name_of_a_local": Sample(
        '''\
        tag = "module"


        def f(n):
            tag = "local"

            class Box:
                tag = tag
                size = n

            return Box.tag, Box.size, tag
        ''',
        [(1,)],
    ),
    "generator": Sample(
        '''\
        def pairs(xs):
            total = 0
            for x in xs:
                total += x
                shown = (x, total)
                yield shown
            total = -total
            yield total


        def f(xs):
            out = list(pairs(xs))
            return out
        ''',
        [([1, 2],)],
        "pairs",
    ),
    "one_line_bodies": Sample(
        '''\
        def f(n):
            a = 1; b = n
            if n: c = a + b; d = c
            else: c = d = 0
            for i in range(n): a += i; b -= i
            return a, b, c, d
        ''',
        [(3,), (0,)],
    ),
    "continued_lines_and_comments": Sample(
        '''\
        def f(n):
            # what comes first
            total = (n +
          1)
          # a comment that stands too far left
            other = total \\
        + 2

            # what comes last
            return total, other
        ''',
        [(3,)],
    ),
    "decorated_function": Sample(
        '''\
        import functools


        def f(n):
            calls = []

            @functools.lru_cache(None)
            def fib(k):
                calls.append(k)
                return k if k < 2 else fib(k - 1) + fib(k - 2)

            r = fib(n)
            return r, len(calls)
        ''',
        [(7,)],
    ),
    "stack_and_frames": Sample(
        '''\
        def f(n):
            a = n
            b = 2
            names = sorted(locals())
            c = eval("a + b")
            return names, c
        ''',
        [(3,)],
    ),
    "with_that_swallows": Sample(
        '''\
        from contextlib import contextmanager


        @contextmanager
        def quiet():
            try:
                yield 1
            except ValueError:
                pass


        class Calm:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return True


        def f(text):
            n = "none"
            with quiet() as one:
                n = "started"
                n = int(text)
            m = "none"
            with Calm():
                m = "started"
                m = int(text) + one
            return n, m
        ''',
        [("5",), ("x",)],
    ),
    "condition_that_is_never_true": Sample(
        '''\
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from decimal import Decimal


        def f(n):
            x: "Decimal" = n

            def g(v: "Decimal") -> "Decimal":
                return v

            y = g(x)
            return y
        ''',
        [(3,)],
    ),
    "sort_key_that_reads_a_local": Sample(
        '''\
        def f(rows):
            out = []
            for col in (0, 1):
                best = sorted(rows, key=lambda r: r[col])
                top = max(best, key=lambda r: r[col])
                out.append((best, top, sum(r[col] for r in rows)))
            return out
        ''',
        [([(1, 9), (2, 3)],)],
    ),
}

if sys.version_info >= (3, 10):
    FUNCTIONS["match_with_captures"] = Sample(
        '''\
        def f(v):
            y = None
            match v:
                case [x, z]:
                    y = x + z
                    n = 2
                case {"k": k, **rest}:
                    y = rest
                    x = k
                case [x, *more] if len(more) > 2:
                    y = more
                case str() as x:
                    pass
                case _:
                    x = 0
            after = (y, x)
            return after
        ''',
        [([1, 2],), ({"k": 1, "j": 2},), ([1, 2, 3, 4],), ("s",), (5,)],
    )

METHODS: Dict[str, Sample] = {
    "private_attribute_and_super": Sample(
        '''\
        class Base:
            def m(self):
                return "base"


        class A(Base):
            def __init__(self):
                self.__c = 1
                self.d = 2

            def g(self):
                a = self.__c
                b = super().m()
                c = self.d
                d = __class__.__name__
                return a, b, c, d


        def f():
            return A().g()
        ''',
        [()],
        "g",
    ),
    "method_of_a_nested_class": Sample(
        '''\
        def f(n):
            scale = n
            scale += 1

            class A:
                def g(self, v):
                    w = v * scale
                    k = type(self).__name__
                    a = A is type(self)
                    return w, k, a

            return A().g(2)
        ''',
        [(3,)],
        "g",
    ),
}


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
