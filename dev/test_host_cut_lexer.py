#!/usr/bin/env python3
"""Regression tests for dev/host_cut.py lexer edge cases (raw strings, macros, EOF bounds)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cut


class HostCutLexerTests(unittest.TestCase):
    def test_macro_ending_in_r_before_string_literal(self):
        src = (
            'inline void host() {\n'
            '  const char* a = STR"hello { world";\n'
            '  const char* b = PRIdPTR" %d }";\n'
            '  const char* c = _R"not_raw";\n'
            '  use(a, b, c);\n'
            '}\n'
            'int after;\n'
        )
        got = host_cut.cut(src, {'__global__', '__device__'})
        self.assertEqual(src.count('\n'), got.count('\n'))
        self.assertNotIn('use(a, b, c)', got)
        self.assertIn('inline void host() ;', got)
        self.assertIn('int after;', got)

    def test_valid_raw_string_prefixes(self):
        for prefix in ('R', 'LR', 'uR', 'UR', 'u8R'):
            src = (
                'inline void host() {\n'
                f'  const auto* s = {prefix}"tag( " }} {{ " )tag";\n'
                '  use(s);\n'
                '}\n'
                'int tail;\n'
            )
            got = host_cut.cut(src, {'__global__', '__device__'})
            self.assertEqual(src.count('\n'), got.count('\n'))
            self.assertNotIn('use(s)', got)
            self.assertIn('inline void host() ;', got)
            self.assertIn('int tail;', got)

    def test_raw_string_does_not_promote_a_fake_directive(self):
        src = (
            'inline void host() {\n'
            '  auto text = u8R"log(\n'
            '#define PRINT_ONLY 1\n'
            ')log";\n'
            '  use(text);\n'
            '}\n'
            '__device__ int next() { return 2; }\n'
        )
        self.assertEqual(host_cut.cut(src, {'__global__', '__device__'}), src)

    def test_raw_string_with_maximum_delimiter(self):
        raw = 'LR"abcdefghijklmnop(" } )no" /* )abcdefghijklmnop"'
        self.assertEqual(host_cut.skip(raw + ' }', 2), len(raw))

    def test_invalid_raw_string_delimiter_does_not_crash(self):
        text = 'R"no_paren" + R"0123456789abcdefg(x)0123456789abcdefg"'
        self.assertEqual(host_cut.skip(text, 1), len('R"no_paren"'))
        idx2 = text.index('"', len('R"no_paren"'))
        self.assertEqual(host_cut.skip(text, idx2), len(text))

    def test_unterminated_tokens_bound_to_eof(self):
        cases = [
            ('/* unterminated block comment', 0),
            ('R"tag(unterminated raw string', 1),
            ('u8R"(unterminated raw string', 3),
            ('"unterminated string', 0),
            ('"trailing backslash\\', 0),
            ("'unterminated char", 0),
            ("'\\", 0),
        ]
        for text, pos in cases:
            with self.subTest(text=text):
                self.assertEqual(host_cut.skip(text, pos), len(text))

    def test_digit_separator_near_eof_and_normal(self):
        self.assertEqual(host_cut.skip("1'", 1), 2)
        self.assertEqual(host_cut.skip("1'0", 1), 3)
        self.assertEqual(host_cut.skip("1'000'000", 1), 2)
        src = (
            'inline int host() {\n'
            "  int x = 1'000'000;\n"
            '  return work(x);\n'
            '}\n'
        )
        got = host_cut.cut(src, {'__global__', '__device__'})
        self.assertNotIn('work(x)', got)
        self.assertIn('inline int host() ;', got)


if __name__ == '__main__':
    unittest.main()
