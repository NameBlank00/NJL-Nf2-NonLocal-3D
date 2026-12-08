"""Run independent mean-field scan lines on several CPU cores.

Each task (e.g. one fixed-mu line of MF-PhaseDiag --Tscan) runs in a forked
worker with the ordinary serial code (MF.get_gap_solution, ...). Inside the
worker MeanField_Potential.save_csv is replaced by a collector, so workers
never touch the CSV files: the rows they would have written are sent back
and the main process writes them with the real save_csv. The numbers are
exactly those of a serial run; only the row order in the CSV differs.

    from mf_parallel import run_parallel
    for result, rows in run_parallel(worker, tasks, jobs):
        ...   # rows are already written to their CSVs

worker(task) -> any picklable result; it must be a module-level function.

Library only (no CLI). Provides:
    default_jobs()                     -> os.cpu_count() - 2 (at least 1)
    run_parallel(worker, tasks, jobs=None, quiet=True)
        generator of (result, rows) per task, in completion order; rows is
        the list of (path, row_dict, columns) the task would have written.
        jobs=None -> default_jobs(); jobs <= 1 or a single task runs
        serially in this process (stdout not silenced). quiet=True silences
        the workers' stdout.
Used by MF-PhaseDiag.py (--Tscan lines) and batch_logs/rerun_mf_thermo.py.
Requires the 'fork' start method (Linux/macOS; not Windows).
"""
import contextlib
import io
import multiprocessing as mp
import os


def default_jobs():
    """All cores but two (at least 1)."""
    return max(1, (os.cpu_count() or 1) - 2)


def _run_one(args):
    worker, task, quiet = args
    import MeanField_Potential as MF

    collected = []
    real_save = MF.save_csv

    def collect(path, row, columns):
        collected.append((path, dict(row), list(columns)))

    MF.save_csv = collect
    try:
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                result = worker(task)
        else:
            result = worker(task)
    finally:
        MF.save_csv = real_save
    return result, collected


def run_parallel(worker, tasks, jobs=None, quiet=True):
    """Yield (result, rows) per task in completion order, after writing the
    task's rows to their CSVs in this (main) process. jobs <= 1 runs
    serially here."""
    import MeanField_Potential as MF

    tasks = list(tasks)
    jobs = default_jobs() if jobs is None else int(jobs)

    if jobs <= 1 or len(tasks) <= 1:
        for task in tasks:
            result, rows = _run_one((worker, task, False))
            for path, row, columns in rows:
                MF.save_csv(path, row, columns)
            yield result, rows
        return

    ctx = mp.get_context("fork")   # workers inherit loaded modules and caches
    with ctx.Pool(min(jobs, len(tasks))) as pool:
        for result, rows in pool.imap_unordered(
            _run_one, [(worker, t, quiet) for t in tasks]
        ):
            for path, row, columns in rows:
                MF.save_csv(path, row, columns)
            yield result, rows
