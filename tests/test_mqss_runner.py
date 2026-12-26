import json
from unittest.mock import Mock

import pytest
from qiskit.providers import JobStatus

from qcenn_mi import mqss_runner as runner


def test_default_is_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "connect", lambda: pytest.fail("unexpected network"))
    path = tmp_path / "echo.json"
    runner.main(["--shots", "256", "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["provider"] == "local-aer"
    assert report["echo"]["shots"] == 256
    assert report["echo"]["observed_echo_return"] == 1


def test_submit_and_rejections(monkeypatch, capsys):
    adapter = Mock()
    backend = Mock(num_qubits=42)
    backend.name = "test"
    adapter.backends.return_value = [backend]
    job = backend.run.return_value
    job.status.return_value = JobStatus.DONE
    job.job_id.return_value = "123"
    circuit, _ = runner.prepare(2)
    job.result.return_value.get_counts.return_value = {"0" * circuit.num_clbits: 100}
    monkeypatch.setattr(runner, "connect", lambda: adapter)
    runner.main(["--submit", "test", "--shots", "100"])
    report = json.loads(capsys.readouterr().out)
    assert report["job_id"] == "123"
    assert report["echo"]["accepted"] == 100
    backend.num_qubits = 1
    with pytest.raises(ValueError, match="capacity"):
        runner.submit(adapter, "test", circuit, 100, 5)
    adapter.backends.return_value = []
    with pytest.raises(ValueError, match="offline"):
        runner.submit(adapter, "test", circuit, 100, 5)
    backend.run.assert_called_once()
