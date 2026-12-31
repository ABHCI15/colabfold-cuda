#!/usr/bin/env python3
"""Regression tests for dev/check_kshard.py ownership & LF_DT_OFF checks."""
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(os.path.dirname(__file__), "check_kshard.py")


def run_check(tree):
    return subprocess.run(
        [sys.executable, SCRIPT, tree],
        capture_output=True,
        text=True,
        check=False,
    )


def make_tree(files):
    td = tempfile.TemporaryDirectory()
    for rel, content in files.items():
        path = os.path.join(td.name, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    return td


class CheckKshardTest(unittest.TestCase):
    def test_valid_owned_and_nested_cases(self):
        td = make_tree({
            "af3/src/af3.cu": '#include "ok.cuh"\n',
            "af3/src/ok.cuh": (
                "__global__ void okInlineK(float* x)\n"
                "#if LF_OWN(0)\n"
                "{ x[0] = 1.0f; }\n"
                "#else\n"
                ";\n"
                "#endif\n"
                "void normalHostHelper() { int a = 1; }\n"
                "#if LF_OWN(2) && SOME_FEATURE\n"
                "#if NESTED_OPT\n"
                "__global__ void okNestedOwnedK(float* x) { x[0] = 2.0f; }\n"
                "#endif\n"
                "#endif\n"
                "__global__ void okRoutedK(float* x)\n"
                "#if LF_OWN2(2, 7)\n"
                "{ x[0] = 3.0f; }\n"
                "#else\n"
                ";\n"
                "#endif\n"
                "#if FEATURE && (LF_OWN2( 3 , 8 ))\n"
                "__global__ void okRoutedOuterK(float* x) { x[0] = 4.0f; }\n"
                "#endif\n"
                "#if LF_OWN_DIFF\n"
                "__global__ void okDiffK(float* x) { x[0] = LF_DT_OFF[0]; }\n"
                "#endif\n"
            ),
        })
        with td:
            r = run_check(td.name)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_rejects_negated_disjunction_and_defined_owner_exprs(self):
        cases = [
            ("negated_pair", "#if !LF_OWN2(2, 7)\n__global__ void negRouteK() {}\n#endif\n", "negRouteK"),
            ("or_pair", "#if LF_OWN2(2, 7) || FEATURE\n__global__ void orRouteK() {}\n#endif\n", "orRouteK"),
            ("bad_pair", "#if LF_OWN2(2)\n__global__ void shortRouteK() {}\n#endif\n", "shortRouteK"),
            ("typo", "#if LF_DIFF_OWN\n__global__ void badSpellingK() {}\n#endif\n", "badSpellingK"),
            ("negated", "#if !LF_OWN(2)\n__global__ void badNegK(float* x) { x[0] = 1; }\n#endif\n", "badNegK"),
            ("disjunction", "#if LF_OWN(2) || SOME_FEATURE\n__global__ void badOrK(float* x) { x[0] = 1; }\n#endif\n", "badOrK"),
            ("defined_diff", "#if defined(LF_OWN_DIFF)\n__global__ void badDefDiffK(float* x) { x[0] = 1; }\n#endif\n", "badDefDiffK"),
            ("defined_kshard", "#if defined(LF_KSHARD)\n__global__ void badDefKsK(float* x) { x[0] = 1; }\n#endif\n", "badDefKsK"),
            ("ifdef_own", "#ifdef LF_OWN_DIFF\n__global__ void badIfdefK(float* x) { x[0] = 1; }\n#endif\n", "badIfdefK"),
            ("nested_unowned", "#if SOME_FEATURE\n#if !LF_OWN(1)\n__global__ void badNestedK(float* x) { x[0] = 1; }\n#endif\n#endif\n", "badNestedK"),
        ]
        for label, body, kname in cases:
            with self.subTest(label=label):
                td = make_tree({
                    "af3/src/af3.cu": '#include "bad.cuh"\n',
                    "af3/src/bad.cuh": body,
                })
                with td:
                    r = run_check(td.name)
                    self.assertNotEqual(r.returncode, 0, f"{label} unexpectedly passed: {r.stdout}")
                    self.assertIn(kname, r.stdout)

    def test_include_behind_weak_expr_is_still_walked(self):
        for label, guard in [
            ("negated_inc", "#if !LF_OWN(2)"),
            ("or_inc", "#if LF_OWN(2) || SOME_FEATURE"),
            ("defined_inc", "#if defined(LF_OWN_DIFF)"),
        ]:
            with self.subTest(label=label):
                td = make_tree({
                    "af3/src/af3.cu": f'{guard}\n#include "hidden.cuh"\n#endif\n',
                    "af3/src/hidden.cuh": "__global__ void hiddenK(float* x) { x[0] = 1; }\n",
                })
                with td:
                    r = run_check(td.name)
                    self.assertNotEqual(r.returncode, 0, f"{label} hid include: {r.stdout}")
                    self.assertIn("hiddenK", r.stdout)

    def test_guarded_declaration_with_body_on_else_branch(self):
        td = make_tree({
            "af3/src/af3.cu": '#include "flip.cuh"\n',
            "af3/src/flip.cuh": (
                "__global__ void flippedK(float* x)\n"
                "#if LF_OWN(0)\n"
                ";\n"
                "#else\n"
                "{ x[0] = 1.0f; }\n"
                "#endif\n"
            ),
        })
        with td:
            r = run_check(td.name)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn("flippedK", r.stdout)

    def test_conditional_attribute_before_unowned_body(self):
        td = make_tree({
            "af3/src/af3.cu": '#include "attr.cuh"\n',
            "af3/src/attr.cuh": (
                "__global__ void leakedAttrK(float* x)\n"
                "#if SOME_FLAG\n"
                "__launch_bounds__(256)\n"
                "#endif\n"
                "{ x[0] = 1.0f; }\n"
            ),
        })
        with td:
            r = run_check(td.name)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn("leakedAttrK", r.stdout)

    def test_split_opening_brace_and_literal_brace_in_owned_branch(self):
        for label, body, kname in [
            (
                "split_brace",
                "__global__ void splitBraceK(float* x)\n"
                "#if LF_OWN(0)\n"
                "{ int a = 1;\n"
                "#else\n"
                "{ int a = 2;\n"
                "#endif\n"
                "  x[0] = (float)a; }\n",
                "splitBraceK",
            ),
            (
                "literal_brace",
                "__global__ void strBraceK(float* x)\n"
                "#if LF_OWN(0)\n"
                '{ const char* s = "{"; (void)s; }\n'
                "#else\n"
                "{}\n"
                "#endif\n",
                "strBraceK",
            ),
        ]:
            with self.subTest(label=label):
                td = make_tree({
                    "af3/src/af3.cu": '#include "b.cuh"\n',
                    "af3/src/b.cuh": body,
                })
                with td:
                    r = run_check(td.name)
                    self.assertNotEqual(r.returncode, 0, f"{label} unexpectedly passed: {r.stdout}")
                    self.assertIn(kname, r.stdout)

    def test_diffusion_driver_and_dt_off_owner(self):
        td = make_tree({
            "af3/src/diffusion_driver_tu.cu": '#include "dt.cuh"\n',
            "af3/src/dt.cuh": (
                "#if LF_OWN(0)\n"
                "__global__ void badDtOffK(float* x) { x[0] = LF_DT_OFF[0]; }\n"
                "#endif\n"
            ),
        })
        with td:
            r = run_check(td.name)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn("LF_DT_OFF needs #if LF_OWN_DIFF", r.stdout)

    def test_live_repository_passes(self):
        r = run_check(REPO_ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 kernels without an owner", r.stdout)


if __name__ == "__main__":
    unittest.main()
