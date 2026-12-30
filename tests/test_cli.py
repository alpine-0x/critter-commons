#!/usr/bin/env python3
"""Black-box CLI acceptance tests for the critter_commons binary."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Small bounded dimensions so all CLI runs finish in a few seconds even under
# Debug + ASan/UBSan and Debug + TSan.
SMALL_SIM_ARGS = [
    "--entities", "24",
    "--max-entities", "128",
    "--ticks", "8",
    "--grid-size", "16",
    "--world-size", "512",
    "--micro-fauna", "16",
    "--max-micro-fauna", "64",
]


def resolve_cli_bin() -> str:
    env_bin = os.environ.get("CC_CLI_BIN", "").strip()
    if env_bin:
        return env_bin
    raise RuntimeError(
        "critter_commons binary path not provided; pass as argv[1] or set CC_CLI_BIN"
    )


def run_cli(args, timeout=60):
    cli_bin = resolve_cli_bin()
    return subprocess.run(
        [cli_bin, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class TestCritterCommonsCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cli_bin = resolve_cli_bin()
        if not Path(cli_bin).is_file():
            raise FileNotFoundError(f"CLI binary does not exist: {cli_bin}")

    def test_help_and_short_help(self):
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                res = run_cli([flag])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("Usage:", res.stdout)
                for expected in (
                    "--serve",
                    "--save-world",
                    "--load-world",
                    "--export-genome",
                    "--disassemble-top",
                    "--biome",
                    "--weather",
                    "--weather-intensity",
                    "--report-every",
                    "--verify-determinism",
                    "--benchmark",
                ):
                    self.assertIn(expected, res.stdout)

    def test_unknown_and_invalid_flags_exit_2(self):
        bad_cases = [
            ["--definitely-unknown-flag"],
            ["--ticks"],
            ["--ticks", "not_a_number"],
            ["--ticks", "-5"],
            ["--entities", "abc"],
            ["--port", "70000"],
            ["--world-size", "nan"],
            ["--world-size", "0"],
            ["--grid-size", "2"],
            ["--weather-intensity", "inf"],
            ["--weather-intensity", "4.5"],
            ["--topology", "mobius"],
            ["--preset", "atlantis"],
            ["--biome", "lunar_crater"],
            ["--weather", "meteor_shower"],
            ["--origin", "orbital"],
        ]
        for args in bad_cases:
            with self.subTest(args=args):
                res = run_cli(args)
                self.assertEqual(
                    res.returncode,
                    2,
                    f"expected exit 2 for {args}, got {res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}",
                )
                self.assertTrue(res.stderr.strip(), f"expected stderr message for {args}")

    def test_missing_load_world_fails_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = os.path.join(tmpdir, "does_not_exist.ccworld")
            res = run_cli(["--load-world", missing_path, *SMALL_SIM_ARGS])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Failed to load .ccworld", res.stderr)

    def test_save_load_export_disassemble_and_report_every(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            world_path = os.path.join(tmpdir, "snap.ccworld")
            genome_path = os.path.join(tmpdir, "top.ccgenome")

            # Run 8 ticks deterministically, saving world + genome + brain disassembly + periodic report
            res_save = run_cli([
                "--seed", "77",
                "--threads", "1",
                "--deterministic",
                "--report-every", "4",
                "--save-world", world_path,
                "--export-genome", genome_path,
                "--disassemble-top",
                *SMALL_SIM_ARGS,
            ])
            self.assertEqual(res_save.returncode, 0, res_save.stderr)
            self.assertIn("Critter Commons 3D Headless Run Complete", res_save.stdout)
            self.assertIn("Ticks:          8 (world tick=8)", res_save.stdout)
            self.assertIn("Saved World:", res_save.stdout)
            self.assertIn("Exported Genome:", res_save.stdout)
            self.assertIn("--- Top Creature CTRNN Brain", res_save.stdout)
            self.assertRegex(res_save.stdout, r"State Hash:\s+0x[0-9a-f]{16}")

            # Periodic telemetry lines for ticks 0, 4, 8
            tick_lines = re.findall(r"^\s*tick=\s*(\d+)\s+alive=", res_save.stdout, re.MULTILINE)
            self.assertEqual(tick_lines, ["0", "4", "8"])

            # Verify binary headers for .ccworld (CCWD) and .ccgenome (CCGN)
            world_bytes = Path(world_path).read_bytes()
            self.assertGreater(len(world_bytes), 64)
            self.assertEqual(world_bytes[:4], b"CCWD")

            genome_bytes = Path(genome_path).read_bytes()
            self.assertGreater(len(genome_bytes), 32)
            self.assertEqual(genome_bytes[:4], b"CCGN")

            # Resume from saved world for 4 more ticks -> total world tick 12
            res_resume = run_cli([
                "--load-world", world_path,
                "--threads", "1",
                "--ticks", "4",
            ])
            self.assertEqual(res_resume.returncode, 0, res_resume.stderr)
            self.assertIn("Ticks:          4 (world tick=12)", res_resume.stdout)
            m_resume = re.search(r"State Hash:\s+(0x[0-9a-f]{16})", res_resume.stdout)
            self.assertIsNotNone(m_resume, res_resume.stdout)

            # Continuous 12-tick run from tick 0 with same seed/config must match hash
            res_cont = run_cli([
                "--seed", "77",
                "--threads", "1",
                "--deterministic",
                "--entities", "24",
                "--max-entities", "128",
                "--ticks", "12",
                "--grid-size", "16",
                "--world-size", "512",
                "--micro-fauna", "16",
                "--max-micro-fauna", "64",
            ])
            self.assertEqual(res_cont.returncode, 0, res_cont.stderr)
            m_cont = re.search(r"State Hash:\s+(0x[0-9a-f]{16})", res_cont.stdout)
            self.assertIsNotNone(m_cont, res_cont.stdout)
            self.assertEqual(m_resume.group(1), m_cont.group(1))

    def test_biome_weather_and_world_options(self):
        res_rain = run_cli([
            "--seed", "19",
            "--threads", "1",
            "--preset", "river_delta",
            "--biome", "swamp",
            "--weather", "rain",
            "--weather-intensity", "1.75",
            "--topology", "toroidal",
            "--origin", "aquatic",
            "--entities", "20",
            "--max-entities", "128",
            "--ticks", "6",
            "--grid-size", "16",
            "--world-size", "512",
            "--micro-fauna", "12",
            "--max-micro-fauna", "64",
        ])
        self.assertEqual(res_rain.returncode, 0, res_rain.stderr)
        self.assertIn("preset=river_delta origin=aquatic (toroidal)", res_rain.stdout)
        self.assertIn("Ticks:          6 (world tick=6)", res_rain.stdout)

        res_off = run_cli([
            "--seed", "19",
            "--threads", "1",
            "--biome", "volcanic",
            "--weather", "off",
            "--weather-intensity", "0.0",
            "--entities", "20",
            "--max-entities", "128",
            "--ticks", "4",
            "--grid-size", "16",
            "--world-size", "512",
            "--micro-fauna", "12",
            "--max-micro-fauna", "64",
        ])
        self.assertEqual(res_off.returncode, 0, res_off.stderr)
        self.assertIn("Ticks:          4 (world tick=4)", res_off.stdout)

    def test_verify_determinism_cli(self):
        res = run_cli([
            "--seed", "314",
            "--threads", "2",
            "--verify-determinism",
            *SMALL_SIM_ARGS,
        ])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Determinism:    PASS (matched 1-thread reference hash)", res.stdout)

    def test_benchmark_fast_parallel_and_strict_bitwise(self):
        # FastParallel benchmark verifies closed-system matter conservation
        res_fast = run_cli([
            "--benchmark",
            "--seed", "99",
            "--threads", "2",
            "--entities", "24",
            "--max-entities", "128",
            "--ticks", "6",
            "--grid-size", "16",
            "--world-size", "512",
            "--micro-fauna", "16",
            "--max-micro-fauna", "64",
        ])
        self.assertEqual(res_fast.returncode, 0, res_fast.stderr)
        self.assertIn("Critter Commons 3D Headless Scaling Benchmark", res_fast.stdout)
        self.assertIn("Mode: FastParallel", res_fast.stdout)
        self.assertIn(
            "FastParallel benchmark passed closed-system matter conservation across all thread counts.",
            res_fast.stdout,
        )

        # StrictBitwise benchmark verifies multi-thread bitwise determinism
        res_det = run_cli([
            "--benchmark",
            "--deterministic",
            "--seed", "99",
            "--threads", "2",
            "--entities", "24",
            "--max-entities", "128",
            "--ticks", "6",
            "--grid-size", "16",
            "--world-size", "512",
            "--micro-fauna", "16",
            "--max-micro-fauna", "64",
        ])
        self.assertEqual(res_det.returncode, 0, res_det.stderr)
        self.assertIn("Mode: StrictBitwise", res_det.stdout)
        self.assertIn("All thread counts matched reference hash", res_det.stdout)
        self.assertIn("PASS", res_det.stdout)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        os.environ["CC_CLI_BIN"] = sys.argv.pop(1)
    unittest.main()
