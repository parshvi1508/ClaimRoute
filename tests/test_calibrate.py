import tempfile
from pathlib import Path

from claimroute.calibrate.platt import PlattCalibrator
from claimroute.types import ClaimType


def test_calibrator_passthrough_when_no_model():
    cal = PlattCalibrator()
    assert cal.calibrate(ClaimType.FACTUAL, 0.7) == 0.7
    assert cal.calibrate(ClaimType.NUMERIC, 0.3) == 0.3


def test_calibrator_train_and_use():
    data = []
    for i in range(50):
        score = i / 50
        label = score > 0.5
        data.append((ClaimType.FACTUAL, score, label))

    cal = PlattCalibrator.train(data)
    low = cal.calibrate(ClaimType.FACTUAL, 0.1)
    high = cal.calibrate(ClaimType.FACTUAL, 0.9)
    assert high > low


def test_calibrator_save_load():
    data = [(ClaimType.FACTUAL, i / 50, i > 25) for i in range(50)]
    cal = PlattCalibrator.train(data)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "cal"
        cal.save(path)
        loaded = PlattCalibrator.load(path)
        orig = cal.calibrate(ClaimType.FACTUAL, 0.5)
        restored = loaded.calibrate(ClaimType.FACTUAL, 0.5)
        assert abs(orig - restored) < 1e-6
