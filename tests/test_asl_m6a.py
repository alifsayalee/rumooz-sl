"""M6a configs: the asl_stgcn runs must use exactly the settings of the experiments they are compared with."""
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1] / "configs" / "experiments"


def load(name: str) -> dict:
    return yaml.safe_load((EXP / f"{name}.yaml").read_text(encoding="utf-8"))


def strip(cfg: dict, drop: tuple = ("name", "conditions", "m5_presets")) -> dict:
    out = {k: v for k, v in cfg.items() if k not in drop}
    out["paths"] = {k: v for k, v in out["paths"].items() if k != "out_dir"}
    return out


def test_m6a_rungs_copy_m5_settings():
    for kind in ("pilot", "grid"):
        m5, m6 = load(f"m5_{kind}"), load(f"m6a_{kind}")
        drop = ("name", "conditions", "m5_presets", "shots") if kind == "grid" else ("name", "conditions", "m5_presets")
        assert strip(m6, drop) == strip(m5, drop)
        assert m6["m5_presets"] == m5["m5_presets"]
        c5, c6 = m5["conditions"], m6["conditions"]
        assert c6["asl_stgcn_B"]["train"] == c5["include_slgcn_B"]["train"]
        assert c6["asl_stgcn_C"]["train"] == c5["include_slgcn_C"]["train"]
        assert c6["asl_stgcn_C"]["head_init"] == c5["include_slgcn_C"]["head_init"] == "zero"
        for c in c6.values():
            assert c["ckpt"] == "asl_stgcn/asl_stgcn.ckpt" and c["config"] == "include_stgcn/include/st_gcn/config.yaml"
    assert load("m6a_grid")["shots"] == [1, 2] and load("m6a_grid")["train"]["save_checkpoint"] is True


def test_m6a_m3proto_is_m4_grid_with_weights_saved():
    m4, m6 = load("m4_grid"), load("m6a_m3proto")
    assert m6["conditions"] == m4["conditions"]
    assert m6["loader"] == m4["loader"] and m6["data"] == m4["data"] and m6["eval"] == m4["eval"]
    t4, t6 = dict(m4["train"]), dict(m6["train"])
    assert t6.pop("save_checkpoint") is True and t6.pop("epochs") == 200
    for t in (t4, t6):
        t.pop("log_every")
    t4.pop("epochs")
    assert t6 == t4
    assert m6["shots"] == [1, 2]
