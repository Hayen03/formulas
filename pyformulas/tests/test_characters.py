"""Formula characters seen from Python. Run with `python -m unittest` in `pyformulas/`."""

import unittest

from pyformulas import Char, Engine, Type


class Characters(unittest.TestCase):
    def test_characters_come_out_as_chars(self):
        e = Engine(1)
        self.assertIsInstance(e.eval("c'a'"), Char)
        self.assertEqual(e.eval("c'a'"), Char("a"))
        self.assertEqual(e.eval("'héllo'[1]"), Char("é"))
        self.assertEqual(e.eval("list('ab')"), [Char("a"), Char("b")])
        self.assertEqual(e.eval("char(97)"), "a")
        self.assertIsInstance(e.eval("c'a' + c'b'"), str)
        self.assertIsInstance(e.eval("str(c'a')"), str)

    def test_chars_round_trip(self):
        e = Engine(1)
        c = e.eval("'abc'[1]")
        self.assertEqual(e.eval("type(x) == char and x == c'b'", x=c), True)
        keys = e.eval("{c'k': 1}")
        self.assertEqual(keys[Char("k")], 1)
        self.assertEqual(keys["k"], 1)

    def test_strings_go_in_as_strings(self):
        e = Engine(1)
        self.assertEqual(e.eval("type(x) == str", x="a"), True)
        self.assertEqual(e.eval("x == c'a'", x="a"), True)
        self.assertEqual(e.eval("int(x[0])", x="a"), 97)

    def test_char_goes_in_as_a_character(self):
        e = Engine(1)
        self.assertEqual(e.eval("type(x) == char", x=Char("a")), True)
        self.assertEqual(e.eval("x", x=Char(97)), "a")
        self.assertEqual(e.eval("x + c'b'", x=Char("é")), "éb")
        self.assertEqual(e.eval("{x: 1}[c'k']", x=Char("k")), 1)

    def test_char_values(self):
        c = Char("a")
        self.assertEqual(str(c), "a")
        self.assertEqual(repr(c), "Char(\"a\")")
        self.assertEqual(int(c), 97)
        self.assertEqual(c, Char(97))
        self.assertEqual(c, "a")
        self.assertEqual("a", c)
        self.assertNotEqual(c, "ab")
        self.assertEqual(hash(c), hash("a"))
        self.assertLess(c, Char("b"))
        self.assertLess(c, "ab")
        self.assertGreater("b", c)
        self.assertEqual(sorted([Char("c"), Char("a"), Char("b")]), ["a", "b", "c"])
        self.assertNotEqual(c, 97)
        with self.assertRaises(TypeError):
            c < 1
        for bad in ("", "ab", -1, 0xD800, 0x110000):
            with self.assertRaises(ValueError):
                Char(bad)
        for bad in (True, 1.5, None):
            with self.assertRaises(TypeError):
                Char(bad)

    def test_char_type(self):
        e = Engine(1)
        self.assertEqual(e.eval("type(c'a')"), Type.CHAR)
        self.assertNotEqual(Type.CHAR, Type.STRING)


if __name__ == "__main__":
    unittest.main()
