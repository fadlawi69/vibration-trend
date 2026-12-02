"""Vibration trend classification and onset estimation.

For every case file <id>.in in MAKEFUN_INPUT_DIR (default /input) holding one
JSON object {"timestamps": [...], "values": [...]}, write <id>.out in
MAKEFUN_OUTPUT_DIR (default /output) holding one JSON object
{"label": <one of the five labels>, "onset_time": <number or null>}.
The classifier is also importable as solve(timestamps, values).

Method, all in log space:
  1. Mask inactive floor readings (a tight low cluster far below the active
     level, or below an absolute floor amplitude when the series has a clear
     active population).  What remains is the active series.
  2. Rules A and B: too few active readings, or too short an active span,
     is insufficient_data regardless of shape.
  3. Drop isolated glitches (single readings far from an otherwise agreeing
     neighbourhood); glitches still count as active readings for the rules.
  4. Search a persistent upward departure (a split of the series into a
     before level and an after level), refine its onset by walking back to
     the baseline, test that the elevation persists, and separate a step
     from a sustained rise by whether the level keeps climbing afterwards.
     For slow climbs, refine the onset again by extrapolating the chord
     between the quarter and three-quarter contrast crossings back to the
     baseline level.
  5. Search a spike: a run of elevated readings that recovers toward the
     earlier baseline, guarded against recurring levels / duty cycles (an
     elevated-fraction veto and a recurrence veto), against restart
     transients (a decaying run right after a long gap), and with a stricter
     path for short runs of two or three readings at coarse sampling.
  6. Any candidate must pass the confirmation gate (enough active readings
     before onset spanning enough days, and enough at or after onset
     spanning enough days) before it is named; a clear departure that can
     be neither confirmed nor dismissed lands in insufficient_data, and a
     departure back to a level the series held before is no change at all.
Everything is deterministic: fixed windows, medians everywhere, no clocks,
no randomness.
"""

import json
import math
import os

SPIKE_FLOOR = 0.24        # minimum log elevation of any accepted spike region
SPIKE_SHORT_FLOOR = 0.45  # stricter floor for two/three-reading spike regions
_ELEV = 0.30              # log elevation above baseline that marks a reading elevated
_FLOOR_ABS = 0.15         # absolute amplitude of inactive floor readings
_MIN_CONTRAST = 0.15      # minimum log contrast of a persistent-change candidate


def _med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    h = n // 2
    if n % 2:
        return s[h]
    return 0.5 * (s[h - 1] + s[h])


def _roll_med(ys, w):
    """Centred rolling median with window w, shrinking at the edges."""
    n = len(ys)
    if n == 0:
        return []
    half = w // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(_med(ys[lo:hi]))
    return out


def _active_mask(values):
    """True for active readings, False for inactive floor readings.

    A reading is inactive when it sits below one twentieth of the series'
    robust upper level (a relative floor, taken at the ninetieth
    percentile so a majority of floor readings cannot drag the reference
    down to themselves), or below the absolute floor amplitude when at
    least fifteen readings clear that amplitude (so a genuinely quiet
    series is not masked away entirely).
    """
    n = len(values)
    if n == 0:
        return []
    srt = sorted(values)
    ref = srt[min(n - 1, int(0.9 * n))]
    abs_on = sum(1 for v in values if v >= _FLOOR_ABS) >= 15
    rel = ref / 20.0
    mask = []
    for v in values:
        low = v < rel or (abs_on and v < _FLOOR_ABS)
        mask.append(not low)
    return mask


def _glitch_flags(ys):
    """Flag isolated readings that disagree with an agreeing neighbourhood.

    A reading is a glitch when both neighbours on each side agree with each
    other (small spread around their median) yet the reading itself sits far
    from that median.  Periodic patterns (alternating duty levels, cycle
    peaks) give the neighbourhood a large spread and are never flagged.
    """
    n = len(ys)
    flags = [False] * n
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                nb.append(ys[j])
        if len(nb) < 2:
            continue
        m = _med(nb)
        spread = _med([abs(x - m) for x in nb])
        if abs(ys[i] - m) > max(0.9, 6.0 * spread + 0.35):
            flags[i] = True
    return flags


def _gate(active_times, onset):
    """The brief's confirmation gate for a change at the given onset."""
    pre = [t for t in active_times if t < onset]
    post = [t for t in active_times if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def _refine_slow(ct, cy, base, onset2, bidx):
    """Stage 3 onset refinement for slow climbs (quartile-chord method).

    On a wide-smoothed copy of the series, find where the level crosses
    a quarter and three quarters of the total contrast, counting only
    crossings the level sustains for a few blocks (a one-block noise
    burst above a threshold is not a crossing).  When that climb takes
    more than ten days, the walk-back onset is biased late, so
    extrapolate the chord between the two crossings back down toward
    the baseline level.  One guard keeps it honest: a departure that
    jumps abruptly across the walk-back onset (the smoothed level four
    blocks either side of it) is a step or the first stage of a
    two-stage change, whose onset the walk-back already found, so it
    is left alone.  Abrupt changes, whose crossings nearly coincide,
    and gap jumps are likewise untouched.
    """
    m = len(cy)
    w = max(4, m // 5)
    ctot = _med(cy[m - w:]) - base
    if ctot <= 0:
        return onset2
    nblocks = 240
    bsz = max(1, (m + nblocks - 1) // nblocks)
    bmed = []
    bt = []
    for s in range(0, m, bsz):
        bmed.append(_med(cy[s:s + bsz]))
        bt.append(ct[min(m - 1, s + bsz - 1)])
    sm = _roll_med(bmed, 5)

    def sustained_crossing(thr):
        # first block at or above thr that stays near it for the next
        # few blocks: a genuine crossing, not a one-block noise burst
        for i in range(len(sm)):
            if sm[i] >= thr and min(sm[i:i + 4]) >= thr - 0.08:
                return i
        return None

    i25 = sustained_crossing(base + 0.25 * ctot)
    i75 = sustained_crossing(base + 0.75 * ctot)
    if i25 is None or i75 is None:
        return onset2
    t25 = bt[i25]
    t75 = bt[i75]
    if t75 - t25 <= 10.0:
        return onset2
    ion = None
    for i in range(len(sm)):
        if bt[i] >= onset2:
            ion = i
            break
    if ion is not None:
        ib = max(0, ion - 4)
        ia = min(len(sm) - 1, ion + 4)
        if sm[ia] - sm[ib] >= 0.30:
            return onset2  # an abrupt jump across the onset: a step, or
            # the first stage of a two-stage change; one climb presumed
    onset3 = t25 - 0.45 * (t75 - t25)
    lo = onset2 - max(10.0, 0.75 * (t75 - t25))
    if onset3 < lo:
        onset3 = lo
    if onset3 > t25:
        onset3 = t25
    if onset3 < ct[0]:
        onset3 = ct[0]
    return onset3


def _persistent(ct, cy, sigma):
    """Best persistent upward departure, or None.

    Returns a dict with the label (step_stable or sustained_rise), the
    refined onset, the post contrast, the post tail level, and diagnostics
    (second-half post median, contrast baseline, smoothed post peak) the
    caller uses to tell a genuine step from one tall excursion that fell
    back.  Candidates whose post tail falls back toward the baseline, or
    whose later post segment still sits near it in its lowest quarter (an
    oscillating level rather than a departure), are rejected here; the
    caller decides what they mean.
    """
    m = len(cy)
    if m < 10:
        return None
    # Split search over block means (prefix sums keep it linear per split).
    nblocks = 480
    bsz = max(1, (m + nblocks - 1) // nblocks)
    bmean = []
    bcount = []
    bstart = []
    for s in range(0, m, bsz):
        seg = cy[s:s + bsz]
        bmean.append(sum(seg) / len(seg))
        bcount.append(len(seg))
        bstart.append(s)
    nb = len(bmean)
    pw = [0.0] * (nb + 1)
    pc = [0] * (nb + 1)
    for i in range(nb):
        pw[i + 1] = pw[i] + bmean[i] * bcount[i]
        pc[i + 1] = pc[i] + bcount[i]
    scored = []
    for s in range(1, nb):
        npre = pc[s]
        npost = pc[nb] - pc[s]
        if npre < 4 or npost < 4:
            continue
        con = (pw[nb] - pw[s]) / npost - pw[s] / npre
        if con <= 0:
            continue
        z = con / (sigma * math.sqrt(1.0 / npre + 1.0 / npost))
        if z >= 4.0:
            scored.append((z, s))
    if not scored:
        return None
    scored.sort(reverse=True)
    # Try the strongest splits in order (a few, kept apart so they are
    # genuinely different candidates): the single best split can be a
    # noise artefact whose segment then fails the persistence tests,
    # while a slightly weaker split is the real departure.
    tried = []
    splits = []
    for z, s in scored:
        if all(abs(s - t) >= 3 for t in tried):
            tried.append(s)
            splits.append(s)
        if len(splits) >= 5:
            break
    for sb in splits:
        cand = _persistent_at(ct, cy, sigma, bstart[sb])
        if cand is not None:
            return cand
    return None


def _persistent_at(ct, cy, sigma, split):
    """Persistent-departure candidate for one chosen split, or None."""
    m = len(cy)
    if split < 1 or split >= m:
        return None
    c_med = _med(cy[split:]) - _med(cy[:split])
    if c_med < _MIN_CONTRAST:
        return None
    # Baseline from the earliest readings, then walk back to its departure.
    # The walk-back baseline uses only the earliest readings (later ones
    # may already be a first stage of the change, and the local level just
    # before a step can sit above the global pre level, which would pull
    # the onset early).  The contrast baseline is then refined to the
    # median of everything before the onset, so a noisy or two-level start
    # cannot dilute the contrast of a small step.  The onset itself sits
    # between the last baseline reading and the first departed one, weighted
    # toward the departed side when the bracketing gap is wide, because a
    # change timed at a reading must not be placed half a wide gap early.
    m0 = min(split, max(6, m // 5))
    if m0 < 3:
        m0 = split
    base = _med(cy[:m0])
    delta = max(0.05, 0.9 * sigma)
    w = 5 if m < 2000 else 7
    sm = _roll_med(cy, w)
    b = split
    while b > 0 and sm[b - 1] > base + delta:
        b -= 1
    if b >= 1:
        gap = ct[b] - ct[b - 1]
        wg = 0.5 if gap <= 4.0 else 0.68
        onset = ct[b - 1] + wg * gap
    else:
        onset = ct[0]
    if b >= 3:
        base = _med(cy[:b])
    post = cy[b:]
    if len(post) < 3:
        return None
    c_post = _med(post) - base
    if c_post < _MIN_CONTRAST:
        return None
    h = max(1, len(post) // 2)
    hb = _med(post[h:]) if len(post) > h else _med(post)
    if hb - base < 0.45 * c_post:
        return None  # the tail of the post segment falls back: temporary
    sp = sorted(post[len(post) // 2:])
    if sp[len(sp) // 4] - base < 0.40 * c_post:
        return None  # a quarter of the later post segment still sits near
        # the baseline: an oscillating level, not a persistent departure
        # (the early post segment of a genuine climb starts at the
        # baseline, so only the later half is a fair test)
    peak_sm = max(_roll_med(post, w))
    third = max(1, len(post) // 3)
    head = _med(post[:third])
    tail = _med(post[len(post) - third:])
    label = "step_stable"
    if tail - head >= max(0.15, 0.30 * c_post):
        label = "sustained_rise"
    onset = _refine_slow(ct, cy, base, onset, b)
    return {"label": label, "onset": onset, "contrast": c_post,
            "tail_level": tail, "hb": hb, "base": base, "peak_sm": peak_sm}


def _spike(ct, cy):
    """Best recovering elevation (spike), or None.

    A candidate is a run of readings elevated above the series baseline
    that afterwards returns near that baseline.  Runs separated by a single
    mildly dipped reading are merged.  Guards: a minimum elevation floor
    (stricter for two/three-reading runs, which must also be level, span at
    least a day, and clear the higher floor at every reading), a recurrence
    veto (no second run near the candidate's level; for short regions, no
    second elevated run at all), an elevated-fraction veto (too much of
    the rest of the series near the spike level means a recurring operating
    level, not a spike), and a restart-transient veto (a run that decays
    across a long preceding gap).
    """
    m = len(cy)
    if m < 8:
        return None
    lb = _med(cy)
    elev = [y > lb + _ELEV for y in cy]
    raw = []
    i = 0
    while i < m:
        if elev[i]:
            j = i
            while j + 1 < m and elev[j + 1]:
                j += 1
            raw.append([i, j])
            i = j + 1
        else:
            i += 1
    runs = []
    for r in raw:
        if runs and r[0] - runs[-1][1] == 2 and cy[runs[-1][1] + 1] > lb + 0.12:
            runs[-1][1] = r[1]
        else:
            runs.append(r)
    best = None
    for ri in range(len(runs)):
        s, e = runs[ri]
        cnt = e - s + 1
        if cnt < 2 or s < 1:
            continue
        seg = cy[s:e + 1]
        level = _med(seg)
        peak = max(seg)
        if level - lb < SPIKE_FLOOR:
            continue
        if cnt <= 3:
            if min(seg) - lb < SPIKE_SHORT_FLOOR:
                continue
            if max(seg) - min(seg) > 0.4:
                continue
            if ct[e] - ct[s] < 1.0:
                continue
        elif level - lb < SPIKE_SHORT_FLOOR and cnt < 6:
            continue
        after = cy[e + 1:]
        if len(after) < 3:
            continue
        if _med(after) - lb > 0.30 or _med(after[:10]) - lb > 0.30:
            continue  # does not recover toward the earlier baseline
        before = cy[:s]
        if before and abs(_med(before) - lb) > 0.30:
            continue  # the run does not sit on this baseline
        veto = False
        for rj in range(len(runs)):
            if rj == ri:
                continue
            s2, e2 = runs[rj]
            if e2 - s2 + 1 < 2:
                continue
            other = _med(cy[s2:e2 + 1])
            if cnt <= 3:
                if other - lb >= SPIKE_FLOOR:
                    veto = True  # short regions need a unique elevation
                    break
            elif other >= level - 0.25:
                veto = True  # a second region near this level: recurrence
                break
        if veto:
            continue
        near = 0
        for k in range(m):
            if k < s or k > e:
                if cy[k] > level - 0.25:
                    near += 1
        if m - cnt > 0 and near / float(m - cnt) > 0.25:
            continue  # too much of the series lives near the spike level
        if ct[s] - ct[s - 1] > 5.0:
            first = seg[0] if cnt < 4 else _med(seg[:2])
            last = seg[-1] if cnt < 4 else _med(seg[len(seg) - 2:])
            if first - last > 0.15:
                continue  # decaying run right after a long gap: a transient
        gap = ct[s] - ct[s - 1]
        wg = 0.5 if gap <= 4.0 else 0.68
        onset = ct[s - 1] + wg * gap
        score = (level - lb, cnt)
        if best is None or score > best[0]:
            best = (score, onset, peak - lb)
    if best is None:
        return None
    return {"onset": best[1], "peak": best[2]}


def _spurious_burst(ct, cy, pers):
    """True when an unconfirmable candidate's level is one the series
    already visits all the time: at least a fifth of the pre-onset
    readings sit near the candidate's tail level.  That is the crest of
    a cycle or a similar wiggle, not a departure; a genuinely new level
    (a late step, a rule-C tail, an ambiguous short segment) has
    essentially no pre-onset readings near it and stays insufficient."""
    onset = pers["onset"]
    pre_t = []
    near = 0
    for k in range(len(ct)):
        if ct[k] < onset:
            pre_t.append(ct[k])
            if abs(cy[k] - pers["tail_level"]) <= 0.15:
                near += 1
    if len(pre_t) < 6 or pre_t[-1] - pre_t[0] < 10.0:
        return False
    return near >= 0.20 * len(pre_t)


def _returns_to_earlier(cy, pers):
    """True when the candidate's tail level is a level the series held at
    its start and later left far below: a return, not a new change."""
    w = max(6, len(cy) // 5)
    first = _med(cy[:w])
    if abs(pers["tail_level"] - first) > 0.15:
        return False
    srt = sorted(cy)
    q10 = srt[max(0, int(0.10 * (len(srt) - 1)))]
    return pers["tail_level"] - q10 >= 0.30


def _classify(ts, vs):
    n = len(ts)
    if n == 0:
        return ("insufficient_data", None)
    ys = [math.log(v) if v > 0 else -30.0 for v in vs]
    act = _active_mask(vs)
    aidx = [i for i in range(n) if act[i]]
    if len(aidx) < 15:
        return ("insufficient_data", None)  # rule A
    at = [ts[i] for i in aidx]
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)  # rule B
    ay = [ys[i] for i in aidx]
    gfl = _glitch_flags(ay)
    cidx = [aidx[k] for k in range(len(aidx)) if not gfl[k]]
    if len(cidx) < 10 or len(cidx) < 0.6 * len(aidx):
        cidx = aidx  # too much flagged: distrust the glitch mask
    ct = [ts[i] for i in cidx]
    cy = [ys[i] for i in cidx]
    m = len(cy)
    diffs = [abs(cy[i + 1] - cy[i]) for i in range(m - 1)]
    sigma = 1.4826 * _med(diffs) / math.sqrt(2.0) if diffs else 0.05
    sigma = min(0.4, max(0.015, sigma))

    pers = _persistent(ct, cy, sigma)
    spike = _spike(ct, cy)
    if pers is not None and _returns_to_earlier(cy, pers):
        pers = None
    if pers is not None and spike is not None:
        if spike["peak"] >= SPIKE_SHORT_FLOOR and pers["contrast"] <= 0.28:
            pers = None  # a strong recovering spike explains the split
        elif (pers["peak_sm"] - pers["hb"] >= 0.45
              and pers["hb"] - pers["base"] <= 0.45 * (pers["peak_sm"] - pers["base"])):
            pers = None  # the split is one tall excursion that fell back
            # toward the baseline, and a real spike candidate exists
    if pers is not None:
        if _gate(at, pers["onset"]):
            return (pers["label"], pers["onset"])
        if spike is not None and _gate(at, spike["onset"]):
            return ("spike_recovery", spike["onset"])
        if not _spurious_burst(ct, cy, pers):
            return ("insufficient_data", None)
        # a level the series already visits: not a departure; fall through
    if spike is not None:
        if _gate(at, spike["onset"]):
            return ("spike_recovery", spike["onset"])
        return ("insufficient_data", None)
    return ("no_change", None)


def solve(timestamps, values):
    """Classify one series; returns (label, onset_time or None)."""
    try:
        return _classify([float(t) for t in timestamps],
                         [float(v) for v in values])
    except Exception:
        return ("insufficient_data", None)


def _run():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(odir, exist_ok=True)
    for name in sorted(os.listdir(idir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(idir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = round(float(onset), 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(odir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    _run()
