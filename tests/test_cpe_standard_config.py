import pytest
import yaml

from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.orchestration.standard_runner import execute_upstream


def load(tmp_path, experiment):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"experiment": experiment}))
    return StandardConfig.load(path)


def test_period_config(tmp_path):
    config = load(tmp_path, {"start_date": "20110901", "end_date": "20111130"})
    assert config.data["experiment"]["date"] == "20111130"
    assert config.data["experiment"]["start_date"] == "20110901"


@pytest.mark.parametrize("experiment", [
    {"start_date": "20110901"},
    {"start_date": "20111130", "end_date": "20110901"},
    {"start_date": "20110230", "end_date": "20110301"},
    {"start_date": "20110901", "end_date": "20111130", "date": "20111001"},
])
def test_invalid_period(tmp_path, experiment):
    with pytest.raises(ValueError):
        load(tmp_path, experiment)


def test_legacy_config(tmp_path):
    config = load(tmp_path, {"date": "20101212"})
    assert config.data["experiment"] == {"date": "20101212"}


def test_period_requires_local_or_e12_input(tmp_path):
    config = load(tmp_path, {"start_date": "20101211", "end_date": "20101212"})
    with pytest.raises(ValueError, match="CPE preprocessing requires local raw_dir or E12 input"):
        execute_upstream(config, until="tracking", run_dir=tmp_path / "run", visualize="off")
    assert not (tmp_path / "run").exists()
