#!/usr/bin/env python3
"""Small source-only fixtures for dev/host_cut.py. No CUDA tools needed."""
from pathlib import Path
import tempfile
import unittest

import host_cut


class CutTests(unittest.TestCase):
    def cut(self, text, *headers):
        result = host_cut.cut(text, host_cut.device_macros([text, *headers]))
        self.assertEqual(text.count('\n'), result.count('\n'))
        return result

    def test_device_aliases_across_headers(self):
        header = ('#define ATTR DEV\n#define DEV __device__\n'
                  '#define GL(x) __global__ \\\n __launch_bounds__(x)\n'
                  '#define EXPORT GL\n#define CYCLE D\n#define D CYCLE\n')
        src = ('ATTR inline int add(int a) { return a + 1; }\n'
               'EXPORT(32) void copy(int* p) { *p = add(1); }\n'
               'inline int host(int a) { return a + 1; }\n')
        self.assertEqual(self.cut(src, header), src[:src.index('inline int host')] + 'inline int host(int a) ;\n')

    def test_multiline_host_body_and_namespace(self):
        src = ('namespace demo {\n'
               'inline void host(int i = int{0}) {\n'
               '  const char *s = R"tag(})tag"; /* { */\n'
               '  if (i) { /* } */ }\n'
               '}\n'
               '__global__ void kernel() { }\n}\n')
        changed = self.cut(src)
        self.assertIn('inline void host(int i = int{0}) ;\n', changed)
        self.assertNotIn('R"tag', changed)
        self.assertEqual(src.splitlines()[5:], changed.splitlines()[5:])

    def test_keep_required_definitions(self):
        src = ('constexpr int n() { return 1; }\n'
               'auto deduced() { return n(); }\n'
               'struct A { int g() { return 1; } int f(); };\n'
               'int A::f() { return n(); }\n'
               'template <class T> T small(T x) { return x; }\n'
               '__host__ __device__ inline void both() { }\n')
        self.assertEqual(src, self.cut(src))

    def test_body_defines_and_conditional_includes(self):
        src = ('inline void host() {\n#if USE\n#define TILE 4\n#else\n'
               '#define TILE 8\n#endif\n int unused = TILE;\n}\n')
        changed = self.cut(src)
        self.assertIn('#if USE\n#define TILE 4\n#else\n#define TILE 8\n#endif', changed)
        self.assertNotIn('unused', changed)
        inc = 'inline void host() {\n#include "macros.inc"\n}\n'
        self.assertEqual(inc, self.cut(inc))
        dual = ('#if USE\ninline void first() {\n#else\ninline void second() {\n#endif\n'
                '#define TILE 8\n}\n')
        self.assertEqual(dual, self.cut(dual))

    def test_changed_text_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'test.cuh'
            dst = Path(tmp) / 'out/test.cuh'
            src.write_text('void host() { int x = 1; }\n')
            job = (str(src), str(dst), {'__global__', '__device__'})
            host_cut.one(job)
            before = dst.stat()
            src.write_text('void host() { int x = 2; }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), 'void host() ;\n')
            self.assertEqual((before.st_ino, before.st_mtime_ns),
                             (dst.stat().st_ino, dst.stat().st_mtime_ns))
            src.write_text('__global__ void kernel() { int x = 2; }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), src.read_text())


if __name__ == '__main__':
    unittest.main()
