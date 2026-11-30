"""Generate PROGRESS.md: a verifiable record of what you've completed.

    python tools/progress.py            # run every module's tests, rewrite PROGRESS.md
    python tools/progress.py --fast     # skip the slow end-to-end training tests

The same script runs in GitHub Actions on every push, so anyone can check the
numbers in PROGRESS.md against an independent run on GitHub's servers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = sorted(p for p in (ROOT / "modules").iterdir() if p.is_dir())
TITLES = {
    "m00_toolkit": "Prerequisites on-ramp", "m01_bandits": "Bandits", "m02_mdp_dp": "MDPs & DP",
    "m03_td": "MC / TD / Q-learning", "m04_function_approx": "Function approximation", "m05_dqn": "DQN",
    "m06_policy_gradient": "Policy gradients", "m07_ppo": "PPO", "m08_continuous_control": "DDPG / TD3 / SAC",
    "m09_model_based": "Model-based & AlphaZero", "m10_exploration": "Exploration", "m11_offline_rl": "Offline RL & OPE",
    "m12_imitation": "Imitation & IRL", "m13_multi_agent": "Multi-agent", "m14_rl_for_llms": "RL for LLMs",
    "m15_rl_in_production": "RL in production", "m16_research_methods": "Research methods",
}


def run_tests(mod: Path, include_slow: bool) -> tuple[int, int] | None:
    tests = list(mod.glob("test_*.py"))
    if not tests:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "r.xml"
        cmd = [sys.executable, "-m", "pytest", str(mod), "-q", "--tb=no", "-p", "no:cacheprovider",
               f"--junitxml={xml}"]
        if include_slow:
            cmd += ["-m", "slow or not slow"]
        env = {k: v for k, v in os.environ.items() if k != "RL_SOLUTIONS"}  # always grade YOUR code
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not xml.exists():
            return (0, len(tests))
        suite = ET.parse(xml).getroot()
        suite = suite if suite.tag == "testsuite" else suite[0]
        total = int(suite.get("tests", 0)) - int(suite.get("skipped", 0))
        bad = int(suite.get("failures", 0)) + int(suite.get("errors", 0))
        return (total - bad, total)


def last_touched(*paths: Path) -> str:
    rel = [str(p.relative_to(ROOT)) for p in paths if p.exists()]
    if not rel:
        return ""
    out = subprocess.run(["git", "log", "-1", "--format=%cs", "--", *rel], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    return out


def status(res, journal_done: bool) -> str:
    if res is None:
        return "✅" if journal_done else "⬜"
    passed, total = res
    if total and passed == total:
        return "✅" if journal_done else "🟢"
    return "🟡" if passed else "⬜"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip slow training tests")
    ap.add_argument("--summary", help="also append the table to this file (GitHub step summary)")
    args = ap.parse_args()

    rows, total_pass, total_tests = [], 0, 0
    for mod in MODULES:
        name = mod.name
        res = run_tests(mod, include_slow=not args.fast)
        journal = ROOT / "journal" / f"{name[:3]}.md"
        journal_done = journal.exists() and journal.stat().st_size > 300
        figs = sorted((mod / "figures").glob("*.png")) if (mod / "figures").exists() else []
        if res:
            total_pass += res[0]; total_tests += res[1]
        tests_cell = f"{res[0]}/{res[1]}" if res else "—"
        journal_cell = f"[notes](journal/{journal.name})" if journal_done else ""
        figs_cell = f"[{len(figs)}](modules/{name}/figures)" if figs else ""
        st = status(res, journal_done)
        date = "" if st == "⬜" else last_touched(mod, journal)
        rows.append(f"| {st} | [{name[1:3]} · {TITLES.get(name, name)}](modules/{name}) "
                    f"| {tests_cell} | {journal_cell} | {figs_cell} | {date} |")

    pct = 100 * total_pass / total_tests if total_tests else 0
    body = "\n".join([
        "# Progress — Applied Reinforcement Learning",
        "",
        f"**Autograder: {total_pass}/{total_tests} tests passing ({pct:.0f}%)** · "
        f"generated {dt.date.today().isoformat()} by `tools/progress.py` · "
        "independently re-run on every push in [GitHub Actions](../../actions).",
        "",
        "Legend: ✅ tests + written work done · 🟢 all tests pass · 🟡 in progress · ⬜ not started",
        "",
        "| | Module | Tests | Journal | Figures | Last update |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "All algorithms are implemented from scratch (NumPy / PyTorch). Tests include end-to-end training "
        "runs that must actually solve the environment.",
        "",
    ])
    (ROOT / "PROGRESS.md").write_text(body, encoding="utf-8")
    print(body)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(body)


if __name__ == "__main__":
    main()
