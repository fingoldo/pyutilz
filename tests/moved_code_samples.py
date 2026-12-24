"""Small functions and modules with one construct each that is easy to get wrong when a part of them moves elsewhere (see ``tests/moved_code_support.py``)."""

from __future__ import annotations

import sys
from typing import Dict

from tests.moved_code_module_samples import MODULES
from tests.moved_code_support import Sample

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

__all__ = ["FUNCTIONS", "METHODS", "MODULES"]
