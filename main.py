"""Vibration trend classification and onset estimation (stdlib only).

Reads one JSON case {timestamps, values} per .in file from MAKEFUN_INPUT_DIR
and writes {label, onset_time} per .out file to MAKEFUN_OUTPUT_DIR. All
analysis is in log space over the active readings (inactive floor blocks
excluded; isolated glitches count as active for the brief's counting rules
but are removed before baseline estimation).
"""
import json
import math
import os
from bisect import bisect_left, insort

INSUFFICIENT = "insufficient_data"
NO_CHANGE = "no_change"
RISE = "sustained_rise"
STEP = "step_stable"
SPIKE = "spike_recovery"

MIN_ACTIVE = 15          # brief rule A
MIN_SPAN = 14.0          # brief rule B
PRE_COUNT, PRE_SPAN = 6, 10.0    # confirmation: strictly before onset
POST_COUNT, POST_SPAN = 7, 14.0  # confirmation: at or after onset
CONTRAST = 0.13          # min log contrast for a real departure (~14%)
SPIKE_FLOOR = 0.24       # min log elevation for a spike candidate (~27%)


def med(xs):
    s = sorted(xs)
    n = len(s)
    h = n // 2
    return s[h] if n % 2 else 0.5 * (s[h - 1] + s[h])


def rollq(x, w, q):
    """Rolling quantile of x with a centred window of width w (shrinks at edges)."""
    n = len(x)
    h = w // 2
    win = sorted(x[:min(n, h + 1)])
    out = []
    for i in range(n):
        out.append(win[int(q * (len(win) - 1))])
        lo = i - h
        if lo >= 0:
            del win[bisect_left(win, x[lo])]
        hi = i + h + 1
        if hi < n:
            insort(win, x[hi])
    return out


def rollq_trail(x, w, q):
    """Rolling quantile over the trailing window x[i-w+1..i] only."""
    n = len(x)
    win = []
    out = []
    for i in range(n):
        insort(win, x[i])
        if len(win) > w:
            del win[bisect_left(win, x[i - w])]
        out.append(win[int(q * (len(win) - 1))])
    return out


def seg_se(seg):
    """Robust standard error of a segment's median."""
    if len(seg) < 3:
        return 0.05
    m = med(seg)
    mad = med([abs(u - m) for u in seg])
    return 1.4826 * mad / math.sqrt(len(seg)) + 1e-9


def significant(diff, seg_a, seg_b):
    if diff <= CONTRAST:
        return False
    return diff > 4.5 * math.hypot(seg_se(seg_a), seg_se(seg_b))


def diff_sigma(x):
    """Noise scale from successive differences (robust to level shifts)."""
    if len(x) < 3:
        return 0.1
    d = [abs(x[i] - x[i - 1]) for i in range(1, len(x))]
    return 1.4826 * med(d) / math.sqrt(2.0) + 1e-9


def active_mask(t, v):
    """True for active readings. A low run is an inactive block when its
    level sits far below the outside level (a rising series' early baseline
    does not) and it spans >= 5 days, has >= 6 readings, or has >= 2 readings
    all deep below the operating level; short shallow low runs are
    duty-cycle lows and stay active, as do isolated low glitches."""
    n = len(v)
    sv = sorted(v)
    high = sv[min(len(sv) - 1, int(0.9 * len(sv)))]
    low_thr = 0.18 * high
    deep_thr = 0.10 * high
    outside = [v[i] for i in range(n) if v[i] >= low_thr]
    out_level = med(outside) if outside else high
    keep = [True] * n
    i = 0
    while i < n:
        if v[i] >= low_thr:
            i += 1
            continue
        j = i
        while j + 1 < n and v[j + 1] < low_thr:
            j += 1
        run_max = max(v[i:j + 1])
        if med(v[i:j + 1]) < 0.12 * out_level and (
                t[j] - t[i] >= 5.0 or j - i + 1 >= 6
                or (j - i + 1 >= 2 and run_max < deep_thr)):
            for k in range(i, j + 1):
                keep[k] = False
        i = j + 1
    return keep


def glitch_mask(x):
    """Isolated single readings far from two mutually consistent neighbours
    whose own level is rare in the series (a duty cycle's recurring level is
    never rare, so its readings are never mistaken for glitches)."""
    n = len(x)
    g = [False] * n
    xs = sorted(x)
    rare = max(3, int(0.04 * n))
    for i in range(1, n - 1):
        a, b, c = x[i - 1], x[i], x[i + 1]
        if abs(a - c) >= 0.4 or abs(b - 0.5 * (a + c)) <= 0.85:
            continue
        near = bisect_left(xs, b + 0.35) - bisect_left(xs, b - 0.35)
        if near <= rare:
            g[i] = True
    return g


def prefix(b):
    p = [0.0]
    for u in b:
        p.append(p[-1] + u)
    return p


def best_split(b, imax=None):
    """Split maximising mean(b[i:]) - mean(b[:i]) (upward changes only);
    imax optionally caps the split index."""
    p = prefix(b)
    m = len(b)
    top = m - 4 if imax is None else min(m - 4, imax)
    best_i, best_s = -1, 0.0
    for i in range(5, top):
        s = (p[m] - p[i]) / (m - i) - p[i] / i
        if s > best_s:
            best_i, best_s = i, s
    return best_i, best_s


def spike_regions(s):
    """Candidate elevated regions grown around the lightly smoothed
    series' highest peaks: each is the contiguous run above pre_level +
    45% of its peak elevation (one dipping reading tolerated). Up to 5."""
    m = len(s)
    peaks = sorted((i for i in range(1, m - 1) if s[i] >= s[i - 1] and s[i] >= s[i + 1]),
                   key=lambda i: -s[i])
    out = []
    used = []
    examined = 0
    for p in peaks:
        if len(out) >= 5 or examined >= 60:
            break
        if p < 3 or m - p < 4 or any(abs(p - u) < 6 for u in used):
            continue
        used.append(p)
        examined += 1
        pre_level = med(s[max(0, p - 40):p])
        thr = pre_level + 0.45 * (s[p] - pre_level)
        j = p
        dip = 0
        while j > 0:
            if s[j - 1] > thr:
                j -= 1
                dip = 0
            elif dip < 1 and j >= 2 and s[j - 2] > thr:
                j -= 1
                dip += 1
            else:
                break
        k = p + 1
        dip = 0
        while k < m:
            if s[k] > thr:
                k += 1
                dip = 0
            elif dip < 1 and k + 1 < m and s[k + 1] > thr:
                k += 1
                dip += 1
            else:
                break
        if j >= 3 and m - k >= 3 and k - j >= 2:
            out.append((j, k))
    return out


def refine_onset(kt, bt, s3, approx, pre_level, margin, contrast, kx=None, mode="step"):
    """Stage 1: walk back from inside the departure on the trailing
    baseline (a centred baseline would leak the departure backwards).
    Stage 2: first sustained crossing of the lightly smoothed series
    above the pre level near that point, interpolated in time (inside a
    wide gap the crossing is placed 65% across). Stage 3: quartile-chord
    extrapolation for gradual departures. Returns (onset, departed idx)."""
    half = bt[:max(6, approx // 2)]
    mad_b = med([abs(u - pre_level) for u in half])
    off1 = min(max(0.45 * margin, 2.5 * mad_b), 0.5 * contrast)
    thr1 = pre_level + off1
    i = approx
    dip = 0
    while i > 0:
        if bt[i - 1] > thr1:
            i -= 1
            dip = 0
        elif dip < 1 and i >= 2 and bt[i - 2] > thr1:
            i -= 1
            dip += 1
        else:
            break
    mad_s = med([abs(u - pre_level) for u in s3[:max(6, approx // 2)]])
    off2 = min(max(0.5 * margin, 2.5 * mad_s), 0.7 * contrast)
    thr2 = pre_level + off2
    reach = pre_level + 0.35 * contrast
    lo = max(0, i - 9)
    hi = min(len(kt) - 1, i + 2)
    j = lo
    while j <= hi:
        if s3[j] > thr2 and med(s3[j:j + 3]) > thr2:
            below = 0
            committed = False
            for u in s3[j:j + 14]:
                if u > reach:
                    committed = True
                    break
                if u <= thr2:
                    below += 1
                    if below >= 2:
                        break
                else:
                    below = 0
            if committed:
                break
        j += 1
    if j > hi:
        j = i
    if j == 0:
        return kt[0], 0
    if kt[j] - kt[j - 1] > 2.0:
        return kt[j - 1] + 0.65 * (kt[j] - kt[j - 1]), j
    y0, y1 = s3[j - 1], s3[j]
    if y1 <= y0:
        return kt[j], j
    f = (thr2 - y0) / (y1 - y0)
    f = min(1.0, max(0.0, f))
    onset = kt[j - 1] + f * (kt[j] - kt[j - 1])
    # a slow gradual departure crosses the threshold late; when the trend
    # just after the crossing is shallow, back-extrapolate it to the
    # threshold for a less biased onset
    j2 = j
    while j2 + 1 < len(kt) and kt[j2 + 1] - kt[j] <= 12.0:
        j2 += 1
    seg = s3[j:j2 + 1]
    if len(seg) >= 6:
        third = len(seg) // 3
        ya, yc = med(seg[:third]), med(seg[-third:])
        ta, tc = med(kt[j:j + third]), med(kt[j2 - third + 1:j2 + 1])
        if tc > ta and ya < thr2 + 0.5 * off2:
            slope = (yc - ya) / (tc - ta)
            if 0.002 < slope and slope * 4 < 0.5 * off2:
                o_fit = ta + (thr2 - ya) / slope
                if kt[j] - 20.0 <= o_fit < onset:
                    onset = o_fit
    # Stage 3 (step/rise only): a gradual departure crosses any fixed
    # threshold late, by an amount growing with the ramp's duration.
    # Measure the empirical rise on a wide-smoothed series — the times it
    # crosses 25% and 75% of the contrast, anchored at approx. Only when
    # that climb takes > 10 days (genuinely gradual; an abrupt change
    # climbs in ~0-3 days and stage 2 locates it) is the onset
    # re-estimated by extrapolating the quartile chord back to the pre
    # level, as a bounded correction of stage 2.
    if mode == "step" and kx is not None and contrast > 0:
        m = len(kt)
        gaps = [kt[i + 1] - kt[i] for i in range(m - 1)]
        dt_med = med(gaps) if gaps else 1.0
        wdt = int(round(9.0 / max(dt_med, 1e-6)))
        wdt = max(3, min(21, wdt))
        if wdt % 2 == 0:
            wdt += 1
        w = rollq(kx, wdt, 0.6)
        thr25 = pre_level + 0.25 * contrast
        thr75 = pre_level + 0.75 * contrast
        a25 = -1
        for i2 in range(approx, 0, -1):
            if w[i2] <= thr25 and w[i2 - 1] <= thr25:
                a25 = i2 + 1
                break
        if a25 >= 0 and a25 < m:
            a75 = -1
            for i2 in range(a25, m):
                if w[i2] >= thr75:
                    a75 = i2
                    break
            if a75 > a25:
                span = kt[a75] - kt[a25]
                if span > 10.0:
                    o_fit = kt[a25] - 0.5 * span
                    if onset - 45.0 <= o_fit <= onset - 3.0:
                        onset = o_fit
    return onset, j


def confirmed(at, first_idx):
    """The brief's confirmation gate, counted on active readings (glitches
    included), split at the first departed active reading."""
    if first_idx < PRE_COUNT or len(at) - first_idx < POST_COUNT:
        return False
    if at[first_idx - 1] - at[0] < PRE_SPAN:
        return False
    if at[-1] - at[first_idx] < POST_SPAN:
        return False
    return True


def excursions(b, thr, min_len=1):
    """Number of separate runs of b strictly above thr, of length >= min_len."""
    n = 0
    run = 0
    for u in b:
        if u > thr:
            run += 1
        else:
            if run >= min_len:
                n += 1
            run = 0
    if run >= min_len:
        n += 1
    return n


def classify(t, v):
    keep = active_mask(t, v)
    at = [t[i] for i in range(len(t)) if keep[i]]
    av = [v[i] for i in range(len(t)) if keep[i]]
    if len(at) < MIN_ACTIVE or at[-1] - at[0] < MIN_SPAN:
        return INSUFFICIENT, None
    x = [math.log(u) for u in av]
    gl = glitch_mask(x)
    kept_pos = [i for i in range(len(at)) if not gl[i]]
    kt = [at[i] for i in kept_pos]
    kx = [x[i] for i in kept_pos]
    m = len(kx)
    if m < 10:
        return INSUFFICIENT, None
    b = rollq(kx, 13, 0.6)
    bt = rollq_trail(kx, 13, 0.6)
    s3 = rollq(kx, 3, 0.6)
    s5 = rollq(kx, 5, 0.6)

    # --- candidate: one upward change (step or rise) ---
    s, _ = best_split(b)
    step_ok = False
    c1 = 0.0
    if s > 0:
        c1 = med(b[s:]) - med(b[:s])
        step_ok = significant(c1, b[:s], b[s:])
        # a two-stage departure: walk the split back through significant
        # sub-splits; the earliest whose following segment is long enough
        # and starts flat (a stage, not the inside of one rise) is onset
        origin = s
        probe = s
        cap = probe - 7
        for _ in range(4):
            if not step_ok or probe < 12:
                break
            s0, _ = best_split(b[:probe], imax=cap)
            if s0 < 0:
                break
            mid = b[s0:probe]
            c0 = med(mid) - med(b[:s0])
            if not significant(c0, b[:s0], mid):
                break
            head = mid[:min(16, len(mid))]
            third = max(1, len(head) // 3)
            trend = med(head[2 * third:]) - med(head[:third])
            if len(mid) >= 12 and trend <= 0.2 * c0:
                origin = s0
                break
            probe = s0
            cap = s0 - 7
        if origin != s:
            s = origin
            c1 = med(b[s:]) - med(b[:s])
            step_ok = significant(c1, b[:s], b[s:])

    # --- candidate: an elevated burst that recovers (spike) ---
    spike_ok = False
    spike_sig = False
    e1 = 0.0
    j = k = -1
    for rj, rk in spike_regions(s3):
        pre_s, mid_s, post_s = s3[:rj], s3[rj:rk], s3[rk:]
        pk = med(mid_s)
        ce1 = pk - med(pre_s)
        ce2 = pk - med(post_s)
        net = med(post_s) - med(pre_s)
        csig = significant(ce1, pre_s, mid_s)
        decay0 = med(mid_s[len(mid_s) // 2:]) < med(mid_s[:max(1, len(mid_s) // 2)]) - 0.3
        after_gap0 = rj > 0 and kt[rj] - kt[rj - 1] > 5.0
        transient0 = after_gap0 and (decay0 or kx[rj] - kx[rk - 1] > 0.15)
        if csig and ce1 > e1 and ce1 >= SPIKE_FLOOR and not transient0:
            spike_sig = True
            e1 = ce1
        decay = decay0
        after_gap = after_gap0
        transient = transient0
        span_ok = kt[rk - 1] - kt[rj] >= 1.0 and rk - rj >= 4
        # an elevation that recurs elsewhere in the series is a recurring
        # operating level, not a one-off spike
        thr_rec = med(pre_s) + 0.5 * ce1
        others = (excursions(s3[:rj], thr_rec, 3)
                  + excursions(s3[rk:], thr_rec, 3))
        # sampling-aware guard: if many readings outside the region also
        # sit near the elevated level, the "spike" is one phase of a duty
        # cycle or a recurring level, whatever its shape
        n_out = m - (rk - rj)
        frac_out = (sum(1 for i2 in range(m)
                        if not (rj <= i2 < rk) and kx[i2] > thr_rec) / n_out
                    if n_out > 0 else 1.0)
        if (csig and ce1 >= SPIKE_FLOOR and ce2 > 0.5 * ce1 and net < 0.55 * ce1
                and span_ok and not transient and others < 2
                and frac_out <= 0.25
                and (ce1 >= 0.35 or (rk - rj >= 6 and others == 0))):
            spike_ok = True
            j, k, e1 = rj, rk, ce1
            break
        # short region: at coarse sampling a genuine multi-day spike can
        # hold only 2-3 readings. Accept only under stricter evidence:
        # every raw reading well elevated and level (a decaying transient
        # head is not), a multi-day span keyed to the timestamps, full
        # recovery, and no other >= 2-reading elevated run anywhere else
        if 2 <= rk - rj < 4 and csig and ce1 >= 0.45:
            raw = kx[rj:rk]
            others2 = (excursions(kx[:max(0, rj - 2)], thr_rec, 2)
                       + excursions(kx[rk + 2:], thr_rec, 2))
            if (not transient and kt[rk - 1] - kt[rj] >= 1.0
                    and min(raw) > med(pre_s) + 0.55 * ce1
                    and max(raw) - min(raw) < 0.35 * ce1
                    and ce2 > 0.6 * ce1 and net < 0.4 * ce1
                    and others2 == 0 and frac_out <= 0.25):
                spike_ok = True
                j, k, e1 = rj, rk, ce1
                break

    if spike_ok:
        pre_level = med(b[:j])
        sig = diff_sigma(kx[:j])
        margin = min(0.35 * e1, max(0.05, 2.0 * sig))
        onset, dep = refine_onset(kt, bt, s5, j + min(2, (k - j) // 2),
                                  pre_level, margin, e1, kx, "spike")
        if confirmed(at, kept_pos[dep]):
            return SPIKE, onset
    if step_ok:
        # the mean-optimal split can sit deep inside a gradual rise, so
        # estimate the pre level from the first half of the pre segment
        pre_level = med(b[:max(6, s // 2)])
        sig = diff_sigma(kx[:s])
        margin = min(0.35 * c1, max(0.05, 2.0 * sig))
        onset, dep = refine_onset(kt, bt, s5, s, pre_level, margin, c1, kx)
        if confirmed(at, kept_pos[dep]):
            post_b = b[dep:]
            # persistence: a genuine change stays departed; a cycle phase
            # falls back below it repeatedly. credibility: the pre
            # baseline must not wander more than the departure itself
            pre_b = b[:dep]
            pre_med = med(pre_b)
            wander = 2.5 * med([abs(u - pre_med) for u in pre_b])
            below = sum(1 for u in post_b if u < pre_level + 0.35 * c1)
            if below <= 0.35 * len(post_b) and wander <= c1:
                label = STEP
                if len(post_b) >= 8:
                    h = len(post_b)
                    a = med(post_b[h // 8:h // 2])
                    c = med(post_b[3 * h // 4:])
                    se = math.hypot(seg_se(post_b[h // 8:h // 2]),
                                    seg_se(post_b[3 * h // 4:]))
                    if c - a > max(0.07, 0.18 * c1, 3.25 * se):
                        label = RISE
                return label, onset

    # --- no confirmed change: rule C tail, then the ambiguous zone ---
    tail_elevated = False
    for ln in (5, 4, 3, 2):
        if m - ln < 8:
            continue
        base = med(b[:-ln])
        tail = kx[-ln:]
        tmed = med(tail)
        if tmed - base < CONTRAST or min(tail) < base + 0.5 * CONTRAST:
            continue
        if max(b[:-ln]) > tmed - 0.05:
            continue  # a return to an earlier high regime, not a departure
        tail_elevated = True
        if kx[-1] - base < 0.55 * (tmed - base):
            continue  # decayed back: a restart transient, not rule C
        pos = bisect_left(at, kt[-ln])
        if pos > 0 and at[-1] - 0.5 * (at[pos - 1] + kt[-ln]) < 7.0:
            return INSUFFICIENT, None
    # recurring operating levels or a strong cycle: the departures repeat,
    # so they are the machine's normal behaviour, not a change
    medb = med(b)

    def band_transitions(series, centre):
        state = 0
        n = 0
        for u in series:
            new = 1 if u > centre + 0.5 * CONTRAST else (-1 if u < centre - 0.5 * CONTRAST else state)
            if new != state and new != 0:
                n += 1
                state = new
        return n

    if (excursions(b, medb + CONTRAST) >= 3 or band_transitions(b, medb) >= 4
            or excursions(s3, med(s3) + CONTRAST) >= 4
            or band_transitions(s3, med(s3)) >= 8):
        return NO_CHANGE, None
    # a "change" whose new level matches an earlier sustained flat regime
    # is a return to that regime, not a departure
    if step_ok or spike_ok:
        post_level = med(b[s:]) if step_ok else med(s3[j:k])
        start = s if step_ok else j
        for a0 in range(0, max(0, start - 9)):
            win = b[a0:a0 + 10]
            wm = med(win)
            if abs(wm - post_level) < 0.05 and med([abs(u - wm) for u in win]) < 0.06:
                return NO_CHANGE, None
    if tail_elevated or step_ok or spike_sig or c1 > CONTRAST:
        return INSUFFICIENT, None
    return NO_CHANGE, None


def solve(t, v):
    try:
        label, onset = classify(t, v)
    except Exception:
        return NO_CHANGE, None
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            case = json.loads(fh.read())
        label, onset = solve(case["timestamps"], case["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-len(".in")]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
