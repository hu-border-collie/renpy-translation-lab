import unittest

from engine_adapters.sugarcube_expressions import is_script_label, parse_expression


class SugarCubeExpressionTests(unittest.TestCase):
    def test_compound_expressions_parse_completely_and_keep_nested_code_opaque(self):
        expressions = (
            "prefix, getLabel (1)",
            "10-getCost (1)",
            '"Cost: " + getCost(1)',
            'cond ? getLabel(1) : "x"',
            "(1 + getCost(1))",
            "a && getLabel()",
            "new Factory (args)?.lookup [key] (nested(1, 2)).name",
            "Object . entries ({[key]: format (value), one, ...rest})",
            "run ([, 1_000n, 0xFF, ...rows,], 1.2e-3)",
            'table ?. ["name"] ?. (lookup (0b1010), fallback())',
            "prefix, /[a-z]+/iu.test (value)",
            "prefix, \x60outer ${format(\x60inner ${value}\x60)}\x60",
            "key ||= (value ?? _fallback)",
            "left === right",
            "left >>>= 3",
            "~value | other",
            "foo (-1, ...rest)",
            "(a ?? b) || c",
            'prefix, import ("./module.js"), getLabel (1)',
            "new.target, getLabel (1)",
            "Price-GetCost (100)",
            "Mr. Smith (1)",
            "api (not)",
            "(label)", '("Heads")', '"Heads"', "'Heads'", "42", "1 + 2", '"A" + "B"', "a ? b : c",
            "(Yes, please)", "Yes, 42", "yes / status", "Yes / getLabel()", "window, please",
            "Hello, Mr. Smith", "Super-Potion (100)", "name", "status", "State", "window", "document",
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIsNotNone(parse_expression(expression))
                self.assertTrue(is_script_label(expression))
        self.assertIsNotNone(parse_expression("prefix, label"))
        self.assertFalse(is_script_label("prefix, label"))
        for expression in ("$label to format (_name)", "ready and ($value isnot false)"):
            with self.subTest(expression=expression):
                self.assertIsNotNone(parse_expression(expression, twine=True))
                self.assertTrue(is_script_label(expression))

    def test_twine_words_in_plain_labels_are_not_operators(self):
        for label in ("Talk to Isaac", "Wait and listen", "Now or later", "not ready", "That is fine"):
            with self.subTest(label=label):
                self.assertFalse(is_script_label(label))

    def test_partial_parse_is_never_enough(self):
        for expression in (
            "getLabel() trailing words", "Rest (50 credits)", "f(,1)", "obj?.", "(f(1)",
            "f({name:})", "prefix,", "a ?? b || c", "-1 ** 2", "obj?.field = 1",
            "\x60score ${}\x60",
        ):
            with self.subTest(expression=expression):
                self.assertIsNone(parse_expression(expression))
                self.assertFalse(is_script_label(expression))

    def test_literal_choices_have_no_script_signal(self):
        for label in (
            "Rest (50 credits)", 'Buy a "Puppy pal" cybernetic companion (1000 credits)',
            "Escape!", "Wait...", "Mr. Smith", "Yes, please", "High - Low",
            "Go back (optional)", "Wait and listen", "Turn to page", "Yes/No", "High - Low, Wait / Continue",
            "Dr. House", "Continue",
        ):
            with self.subTest(label=label):
                self.assertFalse(is_script_label(label))

    def test_operator_precedence_and_associativity(self):
        root = parse_expression("flag = a ? b + c * d : e ** f ** g, next ()")
        self.assertEqual(root.kind, "sequence")
        assignment, call = root.children
        self.assertEqual((assignment.kind, call.kind), ("assignment", "call"))
        conditional = assignment.children[1]
        self.assertEqual(conditional.kind, "conditional")
        _, addition, power = conditional.children
        self.assertEqual((addition.value, addition.children[1].value), ("+", "*"))
        self.assertEqual((power.value, power.children[1].value), ("**", "**"))
