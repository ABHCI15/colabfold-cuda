"""CPU integration test of served.batched with a fixture standalone process."""
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import unittest

import served


def replay(batch, source):
    for number, line in enumerate(batch.read_text().splitlines(), 1):
        output, *flags = shlex.split(line)
        if Path(output).name == "unreadable.pdb":
            print(f"Error (line {number}, missing job)")
            continue
        for path in source.glob("cold*"):
            shutil.copyfile(path, output[:-4] + path.name[4:])
    return 1


class BatchOutputs(unittest.TestCase):
    def test_replayed_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay_dir = root / "replay"
            replay_dir.mkdir()
            command = [sys.executable, str(Path(__file__).resolve()), str(replay_dir)]
            pdb = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"

            def run(mode, port="af3"):
                flags = ["--samples=2", "--confidence=" + mode]
                return served.batched(port, command, [("fold", flags, str(root / "cold.pdb"))], tmp)

            for folder in (root, replay_dir):
                for suffix in ("", "_sample0", "_sample1"):
                    (folder / f"cold{suffix}.pdb").write_text(pdb)
            self.assertEqual(run("none"), [])
            for folder in (root, replay_dir):
                for k in range(2):
                    (folder / f"cold_sample{k}_summary_confidences.json").write_text("{}")
            self.assertEqual(run("summary", "ef2"), [])
            ranking = "seed,sample,ranking_score\n42,0,0.5\n42,1,0.6\n"
            for folder in (root, replay_dir):
                (folder / "cold_ranking_scores.csv").write_text(ranking)
            self.assertEqual(run("summary"), [])
            scores = replay_dir / "cold_ranking_scores.csv"
            scores.write_text(ranking.replace("0.6", "0.4"))
            self.assertEqual(run("summary"), ["fold (batched): _ranking_scores.csv differs from its cold fold"])
            scores.write_text(ranking)
            for folder in (root, replay_dir):
                (folder / "cold_sample0_confidences.json").write_text("{}")
                (folder / "cold_sample1_confidences.json").write_text(" " * (1 << 20) + "{}")
            self.assertEqual(run("full"), [])
            # The same failed write in both runs must not count as a match.
            for suffix in ("_ranking_scores.csv", "_sample0_confidences.json"):
                paths = [folder / ("cold" + suffix) for folder in (root, replay_dir)]
                original = paths[0].read_bytes()
                for path in paths:
                    path.write_bytes(b"")
                with self.subTest(suffix=suffix):
                    self.assertEqual(run("full"), [f"fold (batched): {suffix}: empty output"])
                for path in paths:
                    path.write_bytes(original)
            with (replay_dir / "cold_sample1_confidences.json").open("ab") as f:
                f.write(b" ")
            self.assertEqual(run("full"), ["fold (batched): _sample1_confidences.json differs from its cold fold"])


if __name__ == "__main__":
    if sys.argv[-1].startswith("--batch="):
        sys.exit(replay(Path(sys.argv[-1].split("=", 1)[1]), Path(sys.argv[1])))
    unittest.main()
