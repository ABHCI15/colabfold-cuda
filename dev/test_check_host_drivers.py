#!/usr/bin/env python3
"""Host-text fixtures for check_host_drivers.py. No CUDA tools or headers needed."""
import tempfile
import unittest
from pathlib import Path

from check_host_drivers import DRIVERS, files, scan


class HostDrivers(unittest.TestCase):
    def test_attributes_and_declarations(self):
        source = """
        __attribute__((global)) void declared(int);
        __location__ (global) void first() {}
        __attribute__ ((aligned(16), __global__, used)) void second<int>(int n = 1'024) {}
        __attribute__((__global__)) void third() {}
        __global__ __launch_bounds__(256, 2) void fourth(void (*f)(int)) {}
        """
        self.assertEqual(scan(source), (5, ["first", "second", "third", "fourth"]))

    def test_literal_brackets(self):
        source = r'''
        # 200 "filename.cuh"
        // __global__ void inComment() {}
        auto s = R"tag(this " __global__ void inString() {})tag";
        __global__ void declared(char c = '{', const char* t = ";");
        __attribute__((global)) void actual(const char* s = ")", char c = '[') {}
        '''
        self.assertEqual(scan(source), (2, ["actual"]))

    def test_discovery_and_af2_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            extra = root / "new/src/more.cu"
            extra.parent.mkdir(parents=True)
            extra.write_text("//" + "x" * 5000 + "\n # if LF_KSHARD == 0 && defined (__CUDA_ARCH__)\n#endif\n")
            found = list(files(root))
            self.assertEqual({x for x, _ in found}, DRIVERS | {"new/src/more.cu"})
            self.assertEqual([defs for x, defs in found if x == "af2/src/af2.cu"], [(), ("-DLF_AF2_ONLY=1",)])


if __name__ == "__main__":
    unittest.main()
