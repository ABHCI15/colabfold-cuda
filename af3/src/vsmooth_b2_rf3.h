#pragma once
// Optional Hopper plain --fp8 V-Smooth unlock for Boltz-2 and RoseTTAFold-3 (#901, FASTER.md).
// Bitmask: 0 = off (OpenBind-0 only), 1 = Boltz-2, 2 = RoseTTAFold-3, 3 = both (plain --fp8 only, !allowApprox()).
// Boltz-2 is on: FoldBench round R19, six seeds, DockQ +0.05 [-0.56, +0.64], ligand success 120 of 186 in both.
#ifndef LF_VSMOOTH_B2_RF3
#define LF_VSMOOTH_B2_RF3 1
#endif
