"""RT scheduler and release audit recovery, without a model or simulator."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import audit_rt
    import rt_bench

    return rt_bench, audit_rt


def test_subprocess_retry_preserves_failed_attempt(tmp_path, monkeypatch, bench):
    runner, _ = bench
    case = runner.build_scenarios(["rt_redirect"], [71])[0]
    folder = tmp_path / case.scenario / case.case_id / "release"
    log = folder / "native_actions.jsonl"
    calls = []

    def child(cmd, **kwargs):
        calls.append(cmd)
        folder.mkdir(parents=True, exist_ok=True)
        with log.open("a") as stream:
            stream.write(json.dumps([len(calls)] + [0] * 6) + "\n")
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 17, "", "failure after first action")
        assert len(log.read_text().splitlines()) == 1
        row = json.loads((tmp_path / "rows.jsonl").read_text())
        row.update(status="completed", env_steps=1)
        return subprocess.CompletedProcess(cmd, 0, "RT_ROW_JSON:" + json.dumps(row), "")

    monkeypatch.setattr(runner.subprocess, "run", child)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rt_bench.py",
            "--out",
            str(tmp_path),
            "--modes",
            "release",
            "--seeds",
            "71",
            "--suite",
            "rt_redirect",
            "--num-shards",
            "5",
            "--shard-index",
            "0",
        ],
    )
    assert runner.main() == 1
    old = log.read_bytes()
    assert runner.main() == runner.main() == 0
    assert len(calls) == 2
    assert [p.read_bytes() for p in folder.parent.glob(".failed-*/release/native_actions.jsonl")] == [old]
    assert log.read_bytes() != old


def test_audit_requires_a_replacement_for_each_failure(tmp_path, bench):
    runner, audit = bench
    journal = tmp_path / "rows.jsonl"
    results = []
    for spec in runner.build_scenarios(["all"], [40, 41, 42]):
        for mode in ("release", "pyrua_duplex"):
            row = dict.fromkeys(audit.FIELDS, 0)
            row.update(
                scenario=spec.scenario,
                case_id=spec.case_id,
                seed=spec.seed,
                task=spec.task,
                suite=spec.suite,
                mode=mode,
                status="completed",
                solved=True,
                env_steps=1,
                trigger_fired=True,
                moving_total_shift_m=0.057,
            )
            folder = tmp_path / spec.scenario / spec.case_id / mode
            folder.mkdir(parents=True)
            (folder / "rt_result.json").write_text(json.dumps(row))
            (folder / "native_actions.jsonl").write_text("[0,0,0,0,0,0,1]\n")
            results.append(json.dumps(row))
    error = json.dumps({**json.loads(results[0]), "status": "error_rc_17"})
    journal.write_text("\n".join([error, *results]))
    assert len(audit.audit(tmp_path)) == 180
    # Pre-fix retries could leave an earlier attempt in a non-moving action log.
    retried = json.loads(results[0])
    actions = tmp_path / retried["scenario"] / retried["case_id"] / "release" / "native_actions.jsonl"
    original = actions.read_bytes()
    actions.write_bytes(original * 2)
    with pytest.raises(ValueError, match="Incomplete action record"):
        audit.audit(tmp_path)
    actions.write_bytes(original)
    for invalid in ([error, *results[1:]], [*results, error], [*results, results[0]]):
        journal.write_text("\n".join(invalid))
        with pytest.raises(ValueError):
            audit.audit(tmp_path)


@pytest.mark.parametrize("problem", ["duplicate", "orphan", "nested", "linked", "rename"])
def test_unsafe_retry_never_starts_a_child(tmp_path, monkeypatch, bench, problem):
    runner, _ = bench
    case = runner.build_scenarios(["rt_redirect"], [71])[0]
    mode = "release/other" if problem == "nested" else "release"
    parent = tmp_path / case.scenario / case.case_id
    parent.mkdir(parents=True)
    if problem == "linked":
        target = tmp_path / "other"
        parent.rename(target)
        parent.symlink_to(target, target_is_directory=True)
    folder = parent / mode
    if problem != "linked":
        folder.mkdir(parents=True)
        (folder / "native_actions.jsonl").write_bytes(b"[0,0,0,0,0,0,0]\n")
    if problem != "orphan":
        failed = {"case_id": case.case_id, "mode": mode, "status": "error_rc_17"}
        (tmp_path / "rows.jsonl").write_text(json.dumps(failed) + "\n")
    if problem == "rename":

        def fail(*args):
            raise PermissionError("cannot archive")

        monkeypatch.setattr(Path, "rename", fail)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("child launched"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rt_bench.py",
            "--out",
            str(tmp_path),
            "--suite",
            "rt_redirect",
            "--seeds",
            "71",
            "--modes",
            "release,release" if problem == "duplicate" else mode,
        ],
    )
    with pytest.raises(PermissionError if problem == "rename" else SystemExit):
        runner.main()
    if problem == "linked":
        assert not folder.exists()
    else:
        assert (folder / "native_actions.jsonl").read_bytes() == b"[0,0,0,0,0,0,0]\n"
