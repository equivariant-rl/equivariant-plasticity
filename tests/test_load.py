"""
Tests for src/analysis/load.py: find_runs must never silently drop a run folder.
"""

from src.analysis.load import find_runs


def make_run(root, name: str, files: list[str]) -> str:
    """
    Creates a fake run folder holding empty files with the given names.

    Args:
        root (pathlib.Path): pytest's tmp_path.
        name (str): run folder name.
        files (list[str]): file names to create inside it.

    Returns:
        str: the run folder's path.
    """
    d = root / "continual" / name
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_text("")
    return str(d)


def test_complete_run_is_finished(tmp_path):
    done = make_run(tmp_path, "done", ["config.yaml", "eval.jsonl", "run_info.jsonl"])
    finished, unfinished = find_runs(str(tmp_path))
    assert finished == [done] and unfinished == []


def test_running_run_is_unfinished(tmp_path):
    running = make_run(tmp_path, "running", ["config.yaml", "eval.jsonl"])
    finished, unfinished = find_runs(str(tmp_path))
    assert finished == [] and unfinished == [running]


def test_partial_copy_without_config_is_flagged(tmp_path):
    # The incomplete-rsync case: logs arrived, config.yaml and run_info.jsonl did not
    partial = make_run(tmp_path, "partial", ["eval.jsonl", "episodes.jsonl"])
    finished, unfinished = find_runs(str(tmp_path))
    assert finished == [] and unfinished == [partial]


def test_run_info_without_config_is_unfinished(tmp_path):
    odd = make_run(tmp_path, "odd", ["run_info.jsonl", "eval.jsonl"])
    finished, unfinished = find_runs(str(tmp_path))
    assert finished == [] and unfinished == [odd]


def test_summary_files_at_the_root_are_not_runs(tmp_path):
    # Analysis outputs (CSVs, figures) live next to the run folders and must be ignored
    (tmp_path / "summary.csv").write_text("")
    (tmp_path / "fig_probe.png").write_text("")
    done = make_run(tmp_path, "done", ["config.yaml", "run_info.jsonl"])
    finished, unfinished = find_runs(str(tmp_path))
    assert finished == [done] and unfinished == []