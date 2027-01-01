#!/usr/bin/env python3
"""Regression tests for dev/host_cut.py: comment directives, char prefixes, and CRLF continuations."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cut


class HostCutCommentsLiteralsCrlfTests(unittest.TestCase):
    def cut(self, text, *headers):
        result = host_cut.cut(text, host_cut.device_macros([text, *headers]))
        self.assertEqual(text.count('\n'), result.count('\n'))
        return result

    def test_block_comment_define_not_promoted(self):
        src = (
            'inline void host() {\n'
            '  /*\n'
            '#define FAKE_MACRO 1\n'
            '  */\n'
            '  call(1);\n'
            '}\n'
            'int after;\n'
        )
        got = self.cut(src)
        self.assertNotIn('#define FAKE_MACRO', got)
        self.assertNotIn('call(1)', got)
        self.assertIn('inline void host() ;', got)
        self.assertIn('int after;', got)

    def test_block_comment_define_next_to_real_define(self):
        src = (
            'inline void host() {\n'
            '#define REAL_MACRO 7\n'
            '  /*\n'
            '#define FAKE_MACRO 9\n'
            '  */\n'
            '  call(REAL_MACRO);\n'
            '}\n'
            'int after;\n'
        )
        got = self.cut(src)
        self.assertIn('#define REAL_MACRO 7', got)
        self.assertNotIn('#define FAKE_MACRO', got)
        self.assertNotIn('call(REAL_MACRO)', got)
        self.assertIn('int after;', got)

    def test_line_continued_comment_and_string_define_not_promoted(self):
        src = (
            'inline void host() {\n'
            '  // continued comment \\\n'
            '#define FAKE_COMMENT_MACRO 1\n'
            '  const char* s = "continued string \\\n'
            '#define FAKE_STRING_MACRO 2";\n'
            '  call(s);\n'
            '}\n'
            'int after;\n'
        )
        got = self.cut(src)
        self.assertNotIn('#define FAKE_COMMENT_MACRO', got)
        self.assertNotIn('#define FAKE_STRING_MACRO', got)
        self.assertNotIn('call(s)', got)
        self.assertIn('inline void host() ;', got)
        self.assertIn('int after;', got)

    def test_prefixed_char_literals_not_treated_as_digit_separators(self):
        for prefix in ('L', 'u', 'U', 'u8'):
            with self.subTest(prefix=prefix):
                lit = f"{prefix}'a}}'"
                qpos = lit.index("'")
                self.assertEqual(host_cut.skip(lit + ' tail', qpos), len(lit))
                src = (
                    'inline int host() {\n'
                    f"  int x = {prefix}'a}}';\n"
                    f"  int y = {prefix}'a{{';\n"
                    '  return work(x, y);\n'
                    '}\n'
                    'int after;\n'
                )
                got = self.cut(src)
                self.assertNotIn('work(x, y)', got)
                self.assertIn('inline int host() ;', got)
                self.assertIn('int after;', got)

    def test_hex_and_float_digit_separators_still_skip_single_quote(self):
        for lit in ("1'000'000", "0xdead'beef", "0b1010'0101", "3.141'592", ".500'000", "0x1.a0'bc", "1.5e+1'00"):
            with self.subTest(lit=lit):
                qpos = lit.index("'")
                self.assertEqual(host_cut.skip(lit, qpos), qpos + 1)

    def test_crlf_directive_continuation_in_skip_and_cut(self):
        # Unbalanced brace inside a CRLF-continued macro must not escape skip() and break cut().
        src = (
            '#define OPEN_IF(x) \\\r\n'
            '  if (x) {\r\n'
            'inline void host() {\r\n'
            '  call(1);\r\n'
            '}\r\n'
            'int after;\r\n'
        )
        self.assertEqual(host_cut.skip(src, 0), src.index('\n', src.index('if (x) {')))
        got = self.cut(src)
        self.assertNotIn('call(1)', got)
        self.assertIn('inline void host() ;', got)
        self.assertIn('int after;', got)

    def test_crlf_multiline_define_inside_host_body_preserved(self):
        src = (
            'inline void host() {\r\n'
            '#define MULTILINE_TILE(x) \\\r\n'
            '  ((x) + 4)\r\n'
            '  call(MULTILINE_TILE(1));\r\n'
            '}\r\n'
            'int after;\r\n'
        )
        got = self.cut(src)
        self.assertIn('#define MULTILINE_TILE(x) \\\r\n  ((x) + 4)\r\n', got)
        self.assertNotIn('call(MULTILINE_TILE', got)
        self.assertIn('int after;', got)

    def test_crlf_device_macro_and_conditional_head(self):
        hdr = '#define DEV_ALIAS \\\r\n  __device__\r\n'
        src = (
            'DEV_ALIAS inline int dev_fn(int a) {\r\n'
            '  return a + 1;\r\n'
            '}\r\n'
            'inline bool host_cond(int a\r\n'
            '#if FLAG_A && \\\r\n'
            '    FLAG_B\r\n'
            ', int b = 0\r\n'
            '#endif\r\n'
            ') {\r\n'
            '  return work(a);\r\n'
            '}\r\n'
        )
        got = self.cut(src, hdr)
        self.assertIn('return a + 1;', got)
        self.assertNotIn('return work(a);', got)
        self.assertIn(') ;', got)


if __name__ == '__main__':
    unittest.main()
