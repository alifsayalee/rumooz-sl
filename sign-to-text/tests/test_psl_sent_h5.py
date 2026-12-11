"""Stage H, part 5 (PSL_SENTENCE_PLAN.md, Addendum 76): the run names and the refused calls of h5_train_run.py.
No pack and no torch (the checks run before x_train_run is imported)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))

import h5_train_run as H5  # noqa: E402

OK = ["--h5-variant", "MIX", "--h-pack", "p.npz", "--h-arm", "front", "--part", "x1", "--arm", "p0",
      "--held-out", "ALL", "--out", "o"]


def test_names_and_seeds():
    assert H5.VARIANTS == {"MIX": 0, "MIX100": 100}
    assert H5.run_name("MIX") == "H5_MIX_front_ALL_27658" and H5.run_name("MIX100", 20) == "H5_MIX100_front_ALL_20"
    with pytest.raises(ValueError):
        H5.run_name("B")


def test_checked_passes_the_other_options_on():
    v, rest = H5.checked(OK)
    assert v == "MIX" and "--h5-variant" not in rest and rest[rest.index("--held-out") + 1] == "ALL"
    assert H5.checked(["--h5-variant", "MIX100"] + OK[2:])[0] == "MIX100"


@pytest.mark.parametrize("bad", [
    [x if x != "ALL" else "HFAD3" for x in OK],        # a held-out person: that is part 4
    [x if x != "front" else "all4" for x in OK],
    [x if x != "MIX" else "G1" for x in OK],
    OK + ["--seed", "5"], OK + ["--save-model"], OK + ["--h-people", "person101"], OK + ["--h-limit", "10"],
    OK[:-2],
])
def test_refused_calls(bad, capsys):
    with pytest.raises(ValueError):
        H5.checked(bad)
    assert H5.main(bad) == 2 and "REFUSED" in capsys.readouterr().out
