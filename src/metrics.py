"""Clock reading metrics of the TickTockVQA paper (Choi et al., CVPR 2026 Findings, section 5.2).

Hour accuracy: predicted hour equals the true hour on a 12 hour dial.
Minute accuracy: predicted minute within +-1 minute of the true minute (circular over 60).
The paper's text says +-2 minutes, but its published row for the released It's About Time model
(hour 28.95, minute 25.00, full 18.54, MAE 135.15) is reproduced here only with +-1
(28.93, 24.91, 18.54, 135.06 in deterministic float32; with +-2 the minute accuracy would be
29.45), which is also the
tolerance of the It's About Time paper. +-1 is therefore the primary tolerance; the +-2 variants
are reported as minute_tol2 and full_tol2.
Full time accuracy: hour correct and minute correct.
MAE: mean circular absolute error of the hour (over 12), the minute (over 60) and the total time
in minutes (over 720).
Swap equivalence (S): a reading also counts as correct when it equals the time obtained by
reading the minute hand as the hour hand and the hour hand as the minute hand.

The paper does not release its evaluation code, so `full_total` (total time within the minute
tolerance on the 720 minute dial, which forgives an hour that rolls over at the top of the hour) is reported next to `full` to show
how much the definition matters.
"""
from __future__ import annotations

import numpy as np

TOL = 1


def circ(a, b, period):
    d = np.abs(np.asarray(a) - np.asarray(b)) % period
    return np.minimum(d, period - d)


def swapped_time(h, m):
    """Time read by someone who swaps the hands of a clock showing h:m."""
    h = np.asarray(h)
    m = np.asarray(m)
    hour_hand = (h % 12) + m / 60.0          # hour hand position in hour units
    h_s = np.floor(m / 5.0).astype(int) % 12  # minute hand read as hour hand
    m_s = np.rint(hour_hand * 5.0).astype(int) % 60  # hour hand read as minute hand
    return h_s, m_s


def correct(ph, pm, gh, gm, tol=None):
    tol = TOL if tol is None else tol
    hc = ph == gh
    mc = circ(pm, gm, 60) <= tol
    tc = circ(ph * 60 + pm, gh * 60 + gm, 720) <= tol
    return hc, mc, hc & mc, tc


def scores(ph, pm, gh, gm) -> dict:
    ph, pm, gh, gm = (np.asarray(x).astype(int) for x in (ph, pm, gh, gm))
    hc, mc, fc, tc = correct(ph, pm, gh, gm)
    sh, sm = swapped_time(gh, gm)
    hcs, mcs, fcs, tcs = correct(ph, pm, sh, sm)
    out = {
        "n": int(len(gh)),
        "hour": 100 * hc.mean(),
        "minute": 100 * mc.mean(),
        "full": 100 * fc.mean(),
        "full_total": 100 * tc.mean(),
        "mae_hour": circ(ph, gh, 12).mean(),
        "mae_minute": circ(pm, gm, 60).mean(),
        "mae_total": circ(ph * 60 + pm, gh * 60 + gm, 720).mean(),
        "hour_S": 100 * (hc | hcs).mean(),
        "minute_S": 100 * (mc | mcs).mean(),
        "full_S": 100 * (fc | fcs).mean(),
        # share of all images whose reading matches the hand swapped time (within the minute tolerance) and not the true time
        "swap_errors": 100 * (fcs & ~fc).mean(),
        "hour_off_by_one_with_minute_right": 100 * (mc & (circ(ph, gh, 12) == 1)).mean(),
        "minute_exact": 100 * (pm == gm).mean(),
    }
    _, mc2, fc2, _ = correct(ph, pm, gh, gm, tol=2)
    out["minute_tol2"] = 100 * mc2.mean()
    out["full_tol2"] = 100 * fc2.mean()
    out["mae_total_S"] = np.minimum(circ(ph * 60 + pm, gh * 60 + gm, 720), circ(ph * 60 + pm, sh * 60 + sm, 720)).mean()
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def per_image_full(ph, pm, gh, gm):
    ph, pm, gh, gm = (np.asarray(x).astype(int) for x in (ph, pm, gh, gm))
    return correct(ph, pm, gh, gm)[2]


def bootstrap_ci(per_image: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap interval of a mean over images (returned in percent)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(per_image, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return 100 * float(np.quantile(means, alpha / 2)), 100 * float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Bootstrap interval of mean(a) - mean(b) over the same images, in percentage points."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return 100 * float(np.quantile(d, 0.025)), 100 * float(np.quantile(d, 0.975))


def _selftest():
    gh = np.array([10, 3, 0, 6])
    gm = np.array([10, 59, 0, 30])
    s = scores(gh, gm, gh, gm)
    assert s["full"] == 100 and s["mae_total"] == 0
    # 3:59 read as 4:00 is right under full_total and wrong under full
    s = scores(np.array([4]), np.array([0]), np.array([3]), np.array([59]))
    assert s["full"] == 0 and s["full_total"] == 100
    # 10:10 with the hands swapped reads 2:51
    h_s, m_s = swapped_time(np.array([10]), np.array([10]))
    assert (h_s[0], m_s[0]) == (2, 51), (h_s, m_s)
    s = scores(np.array([2]), np.array([51]), np.array([10]), np.array([10]))
    assert s["full"] == 0 and s["full_S"] == 100 and s["swap_errors"] == 100
    print("metrics self test passed")


if __name__ == "__main__":
    _selftest()
