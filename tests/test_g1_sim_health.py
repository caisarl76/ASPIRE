from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "g1_sim"))

import experiments


def test_health_reports_the_slowest_second_and_the_lowest_pelvis() -> None:
    truth = experiments.SimTruth(1)  # nothing publishes there; rows are fed by hand
    truth.close()
    # 0.5 s of sim time per wall second for the first 2 s, then real time; a dip at 2.5 s
    truth._clock = [(t / 10, (t / 20 if t <= 20 else 1.0 + (t - 20) / 10), 0.4 if t == 25 else 0.78) for t in range(41)]

    health = truth.health(since=0.0)

    assert health["lowest_pelvis_m"] == 0.4
    assert health["slowest_rtf"] == pytest.approx(0.5)
    assert truth.health(since=2.0)["slowest_rtf"] == pytest.approx(1.0)


def test_health_judges_sparse_samples_instead_of_leaving_no_window() -> None:
    truth = experiments.SimTruth(1)
    truth.close()
    # 2.5 Hz at 0.5x real time: no two samples are exactly 1 s apart
    truth._clock = [(t * 0.4, t * 0.2, 0.78) for t in range(10)]
    assert truth.health(since=0.0)["slowest_rtf"] == pytest.approx(0.5)


def test_health_reports_a_stream_that_stopped() -> None:
    truth = experiments.SimTruth(1)
    truth.close()
    now = experiments.time.monotonic()
    # one healthy second, then nothing for 5 s up to now
    truth._clock = [(now - 6.0 + t / 10, t / 10, 0.78) for t in range(11)]
    assert truth.health(since=now - 6.0)["max_gap_s"] == pytest.approx(5.0, abs=0.1)


def test_a_mujoco_reset_is_counted_not_read_as_a_slow_sim() -> None:
    truth = experiments.SimTruth(1)
    truth.close()
    # real time for 2 s, sim time back to 0 at 2 s (a reset), then real time again
    truth._clock = [(t / 10, (t if t < 20 else t - 20) / 10, 0.78) for t in range(41)]
    health = truth.health(since=0.0)
    assert health["sim_resets"] == 1
    assert health["slowest_rtf"] == pytest.approx(1.0)


def test_a_move_off_in_orientation_is_not_reached() -> None:
    import graspgenx_check

    assert graspgenx_check.reached((True, 0.001, 0.0))
    assert not graspgenx_check.reached((True, 0.001, 0.8))  # controller_failed at 0.8 rad
    assert not graspgenx_check.reached((True, 0.001, float("nan")))  # no orientation reported
