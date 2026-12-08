"""Executable counterexamples for the proposed large-BS layouts and PUT1 ABI.

These are design-audit tests, not validation of an implemented NPU backend.
Run directly with Python 3; only the PUT1 test needs a C++17 host compiler.
"""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
ROW_BYTES = 7168
BS = 512
MIB = 1 << 20


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


class DesignCounterexamples(unittest.TestCase):
    def test_direct_local_bf16_merge_changes_result(self):
        # Three exactly representable BF16 expert outputs, weights all one.
        # First two rows reside on one remote rank; third on another rank.
        rows = [1.0, 1 / 256, -1.0]
        self.assertTrue(all(bf16(x) == x for x in rows))
        exact_order = bf16(f32(f32(rows[0] + rows[1]) + rows[2]))
        merged_wire = bf16(f32(bf16(f32(rows[0] + rows[1])) + rows[2]))
        self.assertEqual(exact_order, 1 / 256)
        self.assertEqual(merged_wire, 0)

    def test_4x4_documented_index_exceeds_reserved_bank(self):
        slots = {(peer, group, token)
                 for peer in range(3) for group in range(4) for token in range(BS)}
        required = len(slots) * ROW_BYTES
        self.assertEqual(required, 42 * MIB)
        self.assertGreater(required, 24 * MIB)

    def test_pairfold_member_slot_omits_source_group(self):
        # Rank 4 folds for sources 0, 8, 12. Rank 5 is a member for all three.
        # A slot indexed by member and token aliases all these independent tasks.
        sources = [0, 8, 12]
        self.assertEqual({4 + s % 4 for s in sources}, {4})
        full_keys = {(5, source, 7) for source in sources}
        documented_keys = {(peer, token) for peer, source, token in full_keys}
        self.assertEqual(len(full_keys), 3)
        self.assertEqual(len(documented_keys), 1)

    def test_first_epoch_credit_threshold_underflows(self):
        self.assertEqual((1 - 2) & ((1 << 64) - 1), (1 << 64) - 1)
        self.assertEqual(max(0, 1 - 2), 0)

    def test_last_core_fence_is_not_cross_core_completion(self):
        completed = {3: False, 4: True}
        self.assertTrue(completed[4])
        self.assertFalse(all(completed.values()))

    def test_put1_fixed_owner_and_original_weights_need_adapter(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("C++17 compiler not installed")
        source = r'''
#include <cassert>
#include "deep_ep/impls/ep/ep16_dispatch/metadata.hpp"
int main() {
    using namespace deep_ep::ep16_dispatch::metadata;
    RowPlan p;
    IncludeRow(p, 0, 5);
    IncludeRow(p, 1, 6);
    // Source rank 0 => fixed lane owner rank 4 has no expert row.
    assert(p.reducer == 5 && p.reducer != 4);
    assert(BuildPutRowMeta(true, 5, 512, 0, 7, 0, p).type == 2);
    auto member = BuildPutRowMeta(true, 6, 512, 0, 7, 1, p);
    assert(member.type == 3 && member.d1 == 5);
    uint32_t experts[8] = {120, 144, 384, 384, 384, 384, 384, 384};
    uint32_t weights[8] = {0x3F000000, 0x3E800000};
    uint32_t out[8] = {}, mask = 0;
    BuildSourceTables(true, 0, experts, weights, mask, out);
    assert(mask == 1 && out[0] == 0x3F800000);
    assert(out[0] != weights[0]);
}
'''
        with tempfile.TemporaryDirectory(prefix="ep16-design-contract-") as directory:
            path = Path(directory)
            (path / "check.cpp").write_text(source)
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "deep_ep/include"), str(path / "check.cpp"),
                            "-o", str(path / "check")], check=True)
            subprocess.run([str(path / "check")], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
