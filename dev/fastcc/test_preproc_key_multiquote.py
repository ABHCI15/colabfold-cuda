"""Pure-CPU regression tests for multi-quoted nvcc --dryrun variable assignments in dev/fastcc/preproc_key.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preproc_key


class ParseDryrunMultiQuoteTests(unittest.TestCase):
    def test_multi_double_quoted_flags_preserved_for_shlex(self):
        dryrun = "\n".join([
            '#$ FLAGS="-DFOO=1" "-DBAR=2"',
            '#$ g++ $FLAGS -E "unit.cu" -o "unit.ii"',
        ])
        parsed = preproc_key.parse_dryrun(dryrun, {})
        self.assertIsNotNone(parsed)
        dry_env, _assignments, commands = parsed
        self.assertEqual(dry_env["FLAGS"], '"-DFOO=1" "-DBAR=2"')
        self.assertEqual(commands, [["g++", "-DFOO=1", "-DBAR=2", "-E", "unit.cu", "-o", "unit.ii"]])

    def test_multi_quoted_paths_with_spaces_preserved(self):
        dryrun = "\n".join([
            '#$ INCLUDES="-I/opt/dir one/inc" "-I/opt/dir two/inc"',
            '#$ g++ $INCLUDES -E "unit.cu" -o "unit.ii"',
        ])
        parsed = preproc_key.parse_dryrun(dryrun, {})
        self.assertIsNotNone(parsed)
        _dry_env, _assignments, commands = parsed
        self.assertEqual(
            commands,
            [["g++", "-I/opt/dir one/inc", "-I/opt/dir two/inc", "-E", "unit.cu", "-o", "unit.ii"]],
        )

    def test_multi_single_quoted_flags_preserved(self):
        dryrun = "\n".join([
            "#$ FLAGS='-DFOO=1' '-DBAR=2'",
            '#$ g++ $FLAGS -E "unit.cu" -o "unit.ii"',
        ])
        parsed = preproc_key.parse_dryrun(dryrun, {})
        self.assertIsNotNone(parsed)
        dry_env, _assignments, commands = parsed
        self.assertEqual(dry_env["FLAGS"], "'-DFOO=1' '-DBAR=2'")
        self.assertEqual(commands, [["g++", "-DFOO=1", "-DBAR=2", "-E", "unit.cu", "-o", "unit.ii"]])

    def test_escaped_quotes_inside_multi_double_quoted_assignment(self):
        dryrun = "\n".join([
            '#$ FLAGS="-DMSG=\\"hi\\"" "-DBAR=2"',
            '#$ g++ $FLAGS -E "unit.cu" -o "unit.ii"',
        ])
        parsed = preproc_key.parse_dryrun(dryrun, {})
        self.assertIsNotNone(parsed)
        dry_env, _assignments, commands = parsed
        self.assertEqual(dry_env["FLAGS"], '"-DMSG=\\"hi\\"" "-DBAR=2"')
        self.assertEqual(commands, [["g++", '-DMSG="hi"', "-DBAR=2", "-E", "unit.cu", "-o", "unit.ii"]])

    def test_single_quoted_literals_still_unwrapped(self):
        dryrun = "\n".join([
            '#$ TOP="/fake/cuda"',
            "#$ SINGLE='/opt/tool\\'",
            '#$ EMPTY=""',
            '#$ ESC="hello \\"world\\""',
            '#$ ESC_BS="trail\\\\"',
            '#$ "$TOP/bin/cicc" -o "out.ptx"',
        ])
        parsed = preproc_key.parse_dryrun(dryrun, {})
        self.assertIsNotNone(parsed)
        dry_env, _assignments, commands = parsed
        self.assertEqual(dry_env["TOP"], "/fake/cuda")
        self.assertEqual(dry_env["SINGLE"], "/opt/tool\\")
        self.assertEqual(dry_env["EMPTY"], "")
        self.assertEqual(dry_env["ESC"], 'hello \\"world\\"')
        self.assertEqual(dry_env["ESC_BS"], "trail\\\\")
        self.assertEqual(commands, [["/fake/cuda/bin/cicc", "-o", "out.ptx"]])

    def test_unclosed_trailing_escaped_quote_not_stripped(self):
        # Trailing backslash escapes the final quote; must not strip outer quotes.
        dryrun = "\n".join([
            '#$ BROKEN="unclosed\\"',
            '#$ g++ $BROKEN -E "unit.cu" -o "unit.ii"',
        ])
        self.assertIsNone(preproc_key.parse_dryrun(dryrun, {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
