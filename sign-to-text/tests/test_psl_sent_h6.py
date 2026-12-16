"""Stage H, part 6 (PSL_SENTENCE_PLAN.md, Addendum 79): the run names and the refused calls of h6_train_run.py.
No pack and no torch (the checks run before x_train_run is imported)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

import h6_train_run as H6  # noqa: E402

OK = ["--h6-variant", "MIX", "--h-pack", "p.npz", "--h-arm", "front", "--part", "x1", "--arm", "p0",
      "--held-out", "HFAD3", "--out", "o"]


def test_names_and_seeds():
    assert H6.VARIANTS == {"MIX": 0} and H6.HELD == "HFAD3"
    assert H6.run_name("MIX") == "H6_MIX_front_HFAD3_27658" and H6.run_name("MIX", 20) == "H6_MIX_front_HFAD3_20"
    for bad in ("B", "MIX100"):
        with pytest.raises(ValueError):
            H6.run_name(bad)


def test_checked_passes_the_other_options_on():
    v, rest = H6.checked(OK)
    assert v == "MIX" and "--h6-variant" not in rest and rest[rest.index("--held-out") + 1] == "HFAD3"


@pytest.mark.parametrize("bad", [
    [x if x != "HFAD3" else "ALL" for x in OK],        # nobody held out: that is part 5
    [x if x != "front" else "all4" for x in OK],
    [x if x != "MIX" else "G1" for x in OK],
    OK + ["--seed", "5"], OK + ["--save-model"], OK + ["--h-people", "person101"], OK + ["--h-limit", "10"],
    OK[:-2],
])
def test_refused_calls(bad, capsys):
    with pytest.raises(ValueError):
        H6.checked(bad)
    assert H6.main(bad) == 2 and "REFUSED" in capsys.readouterr().out
