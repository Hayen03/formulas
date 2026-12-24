"""Python classes as formula types. Run with `python -m unittest` in `pyformulas/`."""

import unittest
from dataclasses import dataclass

from pyformulas import Engine, FormulaError


@dataclass(frozen=True, order=True)
class Point:
    x: int
    y: int

    def __add__(self, other):
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        return NotImplemented

    def __mul__(self, k):
        if isinstance(k, int):
            return Point(self.x * k, self.y * k)
        return NotImplemented

    __rmul__ = __mul__

    def __neg__(self):
        return Point(-self.x, -self.y)

    def __bool__(self):
        return bool(self.x or self.y)

    def __getitem__(self, index):
        return (self.x, self.y)[index]

    def __contains__(self, value):
        return value in (self.x, self.y)

    def norm2(self):
        return self.x * self.x + self.y * self.y

    @classmethod
    def origin(cls):
        return cls(0, 0)

    @staticmethod
    def unit(axis):
        return Point(1, 0) if axis == "x" else Point(0, 1)


class Scale:
    """Only defines the right-hand `*`, and is callable."""

    def __init__(self, k):
        self.k = k
        self._secret = "hidden"

    def __rmul__(self, point):
        if isinstance(point, Point):
            return Point(point.x * self.k, point.y * self.k)
        return NotImplemented

    def __call__(self, n):
        return n * self.k


def engine():
    engine = Engine(1)
    engine.register(Point)
    engine.register(Scale)
    return engine


class Construction(unittest.TestCase):
    def test_instances_round_trip(self):
        p = engine().eval("Point(1, 2)")
        self.assertIsInstance(p, Point)
        self.assertEqual(p, Point(1, 2))
        # The same Python object comes back.
        q = Point(3, 4)
        self.assertIs(engine().eval("q", q=q), q)

    def test_members_and_methods(self):
        e = engine()
        self.assertEqual(e.eval("Point(1, 2).y"), 2)
        self.assertEqual(e.eval("Point(3, 4).norm2()"), 25)
        self.assertEqual(e.eval("Point.origin()"), Point(0, 0))
        self.assertEqual(e.eval("Point.unit('y')"), Point(0, 1))
        self.assertEqual(e.eval("p[1]", p=Point(5, 6)), 6)
        self.assertEqual(e.eval("type(p) == Point", p=Point(5, 6)), True)
        self.assertEqual(e.eval("str(Scale(2))").startswith("<"), True)

    def test_private_attributes_stay_hidden(self):
        with self.assertRaises(FormulaError) as caught:
            engine().eval("Scale(2)._secret")
        self.assertEqual(caught.exception.kind, "UnknownMember")
        with self.assertRaises(FormulaError):
            engine().eval("Point(1, 2).__class__")

    def test_exceptions_pass_through(self):
        with self.assertRaises(TypeError):
            engine().eval("Point(1)")


class Operators(unittest.TestCase):
    def test_dunder_methods(self):
        e = engine()
        self.assertEqual(e.eval("Point(1, 2) + Point(3, 4)"), Point(4, 6))
        self.assertEqual(e.eval("Point(1, 2) * 3"), Point(3, 6))
        self.assertEqual(e.eval("3 * Point(1, 2)"), Point(3, 6))
        self.assertEqual(e.eval("-Point(1, 2)"), Point(-1, -2))
        self.assertEqual(e.eval("not Point(0, 0)"), True)
        self.assertEqual(e.eval("2 in Point(1, 2)"), True)
        self.assertEqual(e.eval("Point(1, 2) < Point(1, 3)"), True)
        self.assertEqual(e.eval("Point(1, 2) == Point(1, 2)"), True)
        self.assertEqual(e.eval("Point(1, 2) != Point(2, 1)"), True)

    def test_right_hand_operand_of_another_class(self):
        self.assertEqual(engine().eval("Point(1, 2) * Scale(10)"), Point(10, 20))

    def test_unsupported(self):
        with self.assertRaises(FormulaError) as caught:
            engine().eval("Point(1, 2) - Point(1, 2)")
        self.assertEqual(caught.exception.kind, "UnsupportedOperation")

    def test_callable_instances(self):
        self.assertEqual(engine().eval("Scale(3)(5)"), 15)


class Collections(unittest.TestCase):
    def test_dictionary_keys(self):
        self.assertEqual(engine().eval("{Point(1, 2): 'a'}[Point(1, 2)]"), "a")

    def test_sorting(self):
        self.assertEqual(engine().eval("[Point(2, 0), Point(1, 5)].sort()"), [Point(1, 5), Point(2, 0)])


class Registration(unittest.TestCase):
    def test_custom_name(self):
        e = Engine(1)
        e.register(Point, "Vec")
        self.assertEqual(e.eval("Vec(1, 2)"), Point(1, 2))

    def test_refused_names(self):
        for name in ("int", "if", "args", "1st"):
            with self.assertRaises(ValueError):
                Engine(1).register(Point, name)

    def test_duplicate(self):
        e = engine()
        with self.assertRaises(ValueError):
            e.register(Point)

    def test_namespaced_name(self):
        e = Engine(1)
        e.register(Tile, "geo::Tile")
        tile = e.eval("geo::Tile(3)")
        self.assertEqual(tile, Tile(3))
        self.assertEqual(e.eval("str(type(t))", t=tile), "geo::Tile")
        self.assertEqual(e.eval("let geo = 1 for ::geo::Tile(4).n + geo"), 5)
        with self.assertRaises(FormulaError):
            e.eval("Tile(3)")
        for name in ("geo::", "geo::int", "::Tile", "geo::args"):
            with self.assertRaises(ValueError):
                e.register(Tile, name)


@dataclass(frozen=True)
class Tile:
    n: int


class Namespaces(unittest.TestCase):
    def test_add_global(self):
        e = Engine(1)
        e.add_global("geo::origin", 10)
        e.add_global("geo::units::meter", 2)
        e.add_global("top", 1)
        self.assertEqual(e.eval("geo::origin + geo::units::meter + top"), 13)
        for path in ("", "geo::", "1st", "geo::if"):
            with self.assertRaises(ValueError):
                e.add_global(path, 0)

    def test_namespaced_environments(self):
        from pyformulas import Env
        geo = Env.namespaced("geo", origin=1)
        root = Env.namespaced("", x=3)
        scene = Env(Env(x=2), geo, root)
        e = Engine(1)
        self.assertEqual(e.eval("[x, ::x, geo::origin]", scene), [2, 3, 1])
        self.assertEqual(geo.namespace, "geo")
        self.assertEqual(root.namespace, "")
        self.assertIsNone(Env().namespace)
        self.assertEqual(scene["geo::origin"], 1)
        self.assertEqual(scene["::x"], 3)
        self.assertNotIn("origin", scene)
        with self.assertRaises(FormulaError):
            e.eval("let geo = 0 for geo::origin", scene)
        with self.assertRaises(ValueError):
            Env.namespaced("bad name")

    def test_time_functions(self):
        e = Engine(1)
        self.assertEqual(e.eval("time::fmt(time::date(2026, 12, 24, 18, 30), '%F %T')"), "2026-12-24 18:30:00")
        self.assertEqual(e.eval("time::weekday(time::date(2026, 12, 24))"), 4)

    def test_no_builtins_leaves_out_namespaces(self):
        e = Engine(1, builtins=False, globals={"x": 1})
        self.assertEqual(e.eval("x"), 1)
        for formula in ("max(1, 2)", "time::year(0)"):
            with self.assertRaises(FormulaError):
                e.eval(formula)
        e.add_global("geo::origin", 3)
        self.assertEqual(e.eval("geo::origin"), 3)


if __name__ == "__main__":
    unittest.main()
