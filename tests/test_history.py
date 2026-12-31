import numpy as np
import pandas as pd
import pytest

from polgb_curve import Curve, CurveHistory

B = np.array([0.0612345678, -0.0212345678, 0.01, -0.005])


def _row(day, model='NSS', status='ok', beta=B, **more):
    return dict(date=day, model=model, status=status, **{f'beta{i}': b for i, b in enumerate(beta)}, **more)


def test_only_successful_fits_of_the_model_are_curves():
    h = CurveHistory(pd.DataFrame([_row('2026-01-07'), _row('2026-01-05'), _row('2026-01-06', status='fit_failed'),
                                   _row('2026-01-05', model='NS')]))
    assert [str(d.date()) for d in h.dates] == ['2026-01-05', '2026-01-07']
    assert h.on('2026-01-06') is None and len(h.using('NS')) == 1
    assert h.asof('2026-01-06') is h.on('2026-01-05') and h.asof('2026-01-01') is None


def test_yields_match_the_curve_at_any_tenor():
    h, c = CurveHistory(pd.DataFrame([_row('2026-01-05')])), Curve(B, (1.0, 4.0))
    assert h.par([4, 10]).iloc[0].tolist() == pytest.approx([c.par(4) * 100, c.par(10) * 100])
    assert h.zero([0.5]).iloc[0, 0] == pytest.approx(c.zero(0.5)[0] * 100)


def test_a_saved_history_reads_back_the_same_curves(tmp_path):
    h = CurveHistory(pd.DataFrame([_row('2026-01-05', tau0=1.0, tau1=4.0)]))
    back = CurveHistory.read(h.write(tmp_path / 'curves.csv'))
    assert back.on('2026-01-05').beta == pytest.approx(B, abs=1e-11)


def test_a_stored_curve_keeps_its_own_decay_constants():
    h = CurveHistory(pd.DataFrame([_row('2026-01-05', tau0=0.5, tau1=3.0), _row('2026-01-06')]))
    assert h.on('2026-01-05').taus == (0.5, 3.0) and h.on('2026-01-06').taus == (1.0, 4.0)


def test_merge_replaces_whole_days():
    old = CurveHistory(pd.DataFrame([_row('2026-01-05'), _row('2026-01-06')]))
    new = CurveHistory(pd.DataFrame([_row('2026-01-06', status='too_few_bonds'), _row('2026-01-07')]))
    assert [d.day for d in old.merge(new).dates] == [5, 7]


def test_an_empty_history_answers():
    h = CurveHistory(pd.DataFrame())
    assert len(h) == 0 and h.par().empty and h.asof('2026-01-05') is None
