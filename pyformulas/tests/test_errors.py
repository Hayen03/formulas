"""The exceptions raised for formula errors. Run with `python -m unittest` in `pyformulas/`."""

import sys
import unittest

import pyformulas
from pyformulas import (
    Engine,
    Env,
    Expr,
    ForbiddenAllocationError,
    FormulaError,
    FormulaLimitError,
    FormulaSyntaxError,
    FormulaUserError,
    Function,
)


class Hierarchy(unittest.TestCase):
    def test_classes(self):
        self.assertTrue(issubclass(FormulaError, ValueError))
        for cls in (FormulaSyntaxError, FormulaLimitError, FormulaUserError):
            self.assertTrue(issubclass(cls, FormulaError))
        self.assertTrue(issubclass(ForbiddenAllocationError, FormulaLimitError))
        self.assertEqual(FormulaError.__module__, "pyformulas")

    def test_exported(self):
        for name in ("FormulaError", "FormulaSyntaxError", "FormulaLimitError",
                     "ForbiddenAllocationError", "FormulaUserError"):
            self.assertIs(getattr(pyformulas, name), globals()[name])


class Attributes(unittest.TestCase):
    def test_evaluation_error(self):
        with self.assertRaises(FormulaError) as caught:
            Engine(1).eval("[1, 2, 3][5]")
        error = caught.exception
        self.assertIs(type(error), FormulaError)
        self.assertEqual(error.kind, "IndexOutOfBounds")
        self.assertEqual(error.data, {"index": 5, "length": 3})
        self.assertIn("out of bounds", error.message)
        self.assertIn(error.message, str(error))

    def test_context_outermost_first(self):
        with self.assertRaises(FormulaError) as caught:
            Engine(1).eval("let f = fn v -> v / 0 for f(1) + 1")
        error = caught.exception
        self.assertEqual(error.kind, "DivisionByZero")
        self.assertIsInstance(error.context, list)
        self.assertTrue(error.context, "expected context messages")
        self.assertTrue(all(isinstance(message, str) for message in error.context))
        # The context is what `str` adds before the message.
        self.assertTrue(str(error).startswith(error.context[0]))
        self.assertNotIn(error.context[0], error.message)

    def test_unknown_variable(self):
        with self.assertRaises(FormulaError) as caught:
            Engine(1).eval("missing + 1", x=1)
        self.assertEqual(caught.exception.kind, "UnknownVariable")
        self.assertEqual(caught.exception.data, {"name": "missing"})

    def test_caught_as_value_error(self):
        # Code written for the bindings before these classes existed keeps working.
        with self.assertRaises(ValueError):
            Engine(1).eval("1 // 0")


class Subclasses(unittest.TestCase):
    def test_syntax(self):
        for compile_ in (Expr.compile_expr, lambda source: Engine(1).eval(source)):
            with self.assertRaises(FormulaSyntaxError) as caught:
                compile_("(1 +")
            self.assertEqual(caught.exception.kind, "Syntax")

    def test_lexical(self):
        with self.assertRaises(FormulaSyntaxError) as caught:
            Expr.compile_expr("1 @ 2")
        self.assertEqual(caught.exception.kind, "Lexical")

    def test_step_limit(self):
        with self.assertRaises(FormulaLimitError) as caught:
            Engine(1, max_steps=100).eval("sum([v for v in range(1000)])")
        self.assertEqual(caught.exception.kind, "StepLimit")
        self.assertEqual(caught.exception.data, {"limit": 100})

    def test_recursion_limit(self):
        with self.assertRaises(FormulaLimitError) as caught:
            Engine(1, max_rec=8).eval("let f = fn n -> f(n + 1) for f(0)")
        self.assertEqual(caught.exception.kind, "RecursionLimit")

    def test_forbidden_allocation(self):
        expr = Expr.compile_expr("[x, x]")
        with self.assertRaises(ForbiddenAllocationError) as caught:
            Engine(1).eval(expr, allow_alloc=False, x=1)
        self.assertEqual(caught.exception.kind, "ForbiddenAllocation")
        # It is also a limit error.
        with self.assertRaises(FormulaLimitError):
            Engine(1).eval(expr, allow_alloc=False, x=1)

    def test_user_error(self):
        with self.assertRaises(FormulaUserError) as caught:
            Engine(1).eval("error('boom')")
        self.assertEqual(caught.exception.kind, "User")
        self.assertIn("boom", caught.exception.message)

    def test_invalid_identifier(self):
        with self.assertRaises(FormulaError) as caught:
            Env(**{"not valid": 1})
        self.assertEqual(caught.exception.kind, "InvalidIdentifier")


class PythonExceptions(unittest.TestCase):
    """An exception raised by a wrapped Python function is raised again as itself."""

    def engine(self, f):
        return Engine(1, globals={"f": Function.wrap("f", f)})

    def test_original_exception_propagates(self):
        class Custom(Exception):
            pass

        original = Custom("from python")

        def fail(value):
            raise original

        with self.assertRaises(Custom) as caught:
            self.engine(fail).eval("1 + f(2)")
        self.assertIs(caught.exception, original)

    def test_builtin_exception_type_is_kept(self):
        def fail(value):
            return {}[value]

        with self.assertRaises(KeyError):
            self.engine(fail).eval("f('missing')")

    @unittest.skipIf(sys.version_info < (3, 11), "exception notes need Python 3.11")
    def test_note_says_where(self):
        def fail(value):
            raise RuntimeError("nope")

        with self.assertRaises(RuntimeError) as caught:
            self.engine(fail).eval("1 + f(2)")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertEqual(len(notes), 1)
        self.assertIn("While evaluating a formula", notes[0])

    def test_try_catches_python_exceptions(self):
        def fail(value):
            raise RuntimeError("nope")

        engine = self.engine(fail)
        self.assertEqual(engine.eval("try(fn -> f(1), fn e -> e.kind)"), "Host")

    def test_unsupported_return_value(self):
        # Converting the result fails in the bindings, with a Python TypeError.
        with self.assertRaises(TypeError):
            self.engine(lambda value: object()).eval("f(1)")


if __name__ == "__main__":
    unittest.main()
