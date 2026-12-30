import json
import subprocess
import sys
from pathlib import Path


def test_end_to_end_scripts(tmp_path: Path):
    exp1 = tmp_path / "exp1"
    exp2 = tmp_path / "exp2"
    figs = tmp_path / "figs"
    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    subprocess.run(
        [py, str(root / "scripts/run_exp1_ood.py"), "--output-dir", str(exp1), "--seeds", "2", "3", "--max-steps", "50"],
        check=True,
        cwd=root,
    )
    subprocess.run(
        [py, str(root / "scripts/run_exp2_ablation.py"), "--output-dir", str(exp2), "--seeds", "2", "--max-steps", "50"],
        check=True,
        cwd=root,
    )
    assert (exp1 / "exp1_summary.csv").stat().st_size > 0
    assert (exp2 / "exp2_ablation.csv").stat().st_size > 0
    subprocess.run(
        [
            py,
            str(root / "scripts/plot_results.py"),
            "--exp1-dir",
            str(exp1),
            "--exp2-dir",
            str(exp2),
            "--output-dir",
            str(figs),
        ],
        check=True,
        cwd=root,
    )
    pngs = list(figs.glob("*.png"))
    assert pngs, "expected PNG figures"
    assert all(p.stat().st_size > 100 for p in pngs)
    summary = json.loads((exp1 / "exp1_summary.json").read_text())
    assert len(summary) > 0