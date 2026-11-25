from pathlib import Path

import pytest

from ripple.feasibility.config import load_config

CONFIG = Path(__file__).parents[1] / "configs" / "feasibility.yaml"


def test_config_loads_with_all_gates():
    cfg = load_config(CONFIG)
    assert set(cfg["gates"]) == {"G1", "G2", "G3", "G4"}
    assert cfg["events"]["primary_sigma"] in cfg["events"]["sigma_thresholds"]


def test_config_rejects_unlabelled_graph(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG.read_text().replace("label: PROXY", "label: LLM"))
    with pytest.raises(ValueError, match="PROXY"):
        load_config(bad)
