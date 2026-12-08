"""More soundtrack options for the promo, each synthesized and timed to the cut.

Every style shares the same sync map (seconds in the finished video):
  ~7.7   verse starts (after title card + splash)
  30.8   first materialize   -> drop with impact
  41.4   switch back empty   -> stop hit, breakdown
  ~51.2  dining materialize  -> fill, final chorus with impact
  ~58.7  final chord, rings out to 59.8

Usage: python make_music_options.py <style> <out.wav>
Styles: disco, synthpop, chiptune.   Needs numpy and scipy.
"""
import math
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

SR = 44100
DUR = 59.8
N = int(DUR * SR)
rng = np.random.default_rng(11)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(n):
    return np.arange(n) / SR


def lp(x, fc, order=2):
    b, a = butter(order, min(fc, SR / 2 - 100) / (SR / 2))
    return lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = butter(order, fc / (SR / 2), btype="high")
    return lfilter(b, a, x)


def bp(x, f0, q):
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * q)
    return lfilter([al, 0, -al], [1 + al, -2 * np.cos(w), 1 - al], x)


def env(n, a=0.003, d=0.3, length=None, rel=0.03):
    t = tt(n)
    e = np.minimum(1, t / a) * np.exp(-t / d)
    if length is not None:
        e *= np.clip((length + rel - t) / rel, 0, 1)
    return e


# ------------------------------------------------------------------- waves --
def saw(f, n):
    return 2 * ((f * tt(n) + rng.random()) % 1) - 1


def square(f, n, duty=0.5):
    return np.where(((f * tt(n)) % 1) < duty, 0.5, -0.5)


def tri(f, n):
    return 2 * np.abs(2 * ((f * tt(n)) % 1) - 1) - 1


def norm(x):
    return x / max(1e-9, np.abs(x).max())


# ------------------------------------------------------------------- drums --
def kick(punch=1.0):
    n = int(0.4 * SR)
    t = tt(n)
    f = 48 + 110 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.18)
    click = hp(rng.standard_normal(n), 3000) * env(n, 0.0005, 0.003) * 0.3 * punch
    return np.tanh(1.4 * (body + click))


def clap(seed=0):
    r = np.random.default_rng(seed)
    n = int(0.3 * SR)
    t = tt(n)
    e = np.zeros(n)
    for k, off in enumerate((0, 0.01, 0.021)):
        e += (t >= off) * np.exp(-np.maximum(t - off, 0) / (0.006 if k < 2 else 0.09))
    return norm(bp(r.standard_normal(n) * e, 1250, 0.8))


def snare():
    n = int(0.25 * SR)
    body = np.sin(2 * np.pi * 185 * tt(n)) * env(n, 0.001, 0.06)
    noise = norm(bp(rng.standard_normal(n), 2800, 0.5)) * env(n, 0.001, 0.09)
    return 0.55 * body + 0.7 * noise + 0.5 * clap(3)[:n]


def hat(open_=False):
    n = int((0.35 if open_ else 0.07) * SR)
    x = norm(hp(rng.standard_normal(n), 7000))
    return x * env(n, 0.0005, 0.12 if open_ else 0.02) * 0.5


def crash():
    n = int(2.2 * SR)
    return norm(hp(rng.standard_normal(n), 4000)) * env(n, 0.001, 0.7) * 0.6


def impact():
    n = int(1.6 * SR)
    t = tt(n)
    f = 38 + 60 * np.exp(-t / 0.12)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.5)


def riser(seconds):
    n = int(seconds * SR)
    t = np.linspace(0, 1, n)
    x = rng.standard_normal(n)
    out = np.empty(n)
    y = 0.0
    cut = 0.005 + 0.45 * t ** 2.2
    for i in range(n):
        y += cut[i] * (x[i] - y)
        out[i] = y
    sweep = np.sin(2 * np.pi * np.cumsum(150 + 1800 * t ** 2.5) / SR) * 0.2
    return (norm(out) * 0.8 + sweep) * t ** 2


# chip drums
def chip_noise(n, rate):
    hold = max(1, int(SR / rate))
    v = np.sign(rng.standard_normal(n // hold + 1))
    return np.repeat(v, hold)[:n] * 0.5


def chip_kick():
    n = int(0.18 * SR)
    t = tt(n)
    f = 50 + 200 * np.exp(-t / 0.02)
    ph = np.cumsum(f) / SR
    return (2 * np.abs(2 * (ph % 1) - 1) - 1) * env(n, 0.001, 0.08)


def chip_snare():
    n = int(0.16 * SR)
    return chip_noise(n, 9000) * env(n, 0.001, 0.06) + 0.3 * square(220, n) * env(n, 0.001, 0.02)


def chip_hat():
    n = int(0.04 * SR)
    return chip_noise(n, 22000) * env(n, 0.0005, 0.012) * 0.6


# ----------------------------------------------------------------- tonal --
CACHE = {}


def cached(key, fn):
    if key not in CACHE:
        CACHE[key] = fn()
    return CACHE[key]


def pluck_synth(m, length, cutoff=900, bright=0.06, decay=0.25, wave="saw"):
    def make():
        n = int((length + 0.05) * SR)
        raw = saw(hz(m), n) if wave == "saw" else square(hz(m), n, 0.3) * 2
        low = lp(raw, cutoff)
        t = tt(n)
        e = np.minimum(1, t / 0.002) * np.clip((length + 0.05 - t) / 0.05, 0, 1)
        return (low * np.exp(-t / decay) + (raw - low) * np.exp(-t / bright) * 0.7) * e
    return cached(("pluck", m, length, cutoff, bright, decay, wave), make)


def supersaw(midis, length, cutoff=5000, a=0.01, decay=None, sustain=1.0, rel=0.15, voices=5, spread=0.16):
    def make():
        n = int((length + rel) * SR)
        t = tt(n)
        L = np.zeros(n)
        R = np.zeros(n)
        for m in midis:
            for v in range(voices):
                d = (v - (voices - 1) / 2) / ((voices - 1) / 2)
                s = saw(hz(m) * 2 ** (d * spread / 12), n)
                p = d * 0.8
                L += s * math.sqrt((1 - p) / 2)
                R += s * math.sqrt((1 + p) / 2)
        e = np.minimum(1, t / a)
        if decay:
            e = e * (sustain + (1 - sustain) * np.exp(-t / decay))
        e *= np.clip((length + rel - t) / rel, 0, 1)
        g = 1 / (len(midis) * math.sqrt(voices))
        return np.vstack([lp(L, cutoff), lp(R, cutoff)]) * e * g
    return cached(("ss", tuple(midis), length, cutoff, a, decay, sustain, rel), make)


def ks(m, length=0.18, damp=0.46, bright=0.6):
    def make():
        p = max(2, int(round(SR / hz(m))))
        n = int(length * SR)
        burst = np.zeros(n)
        burst[:p] = rng.uniform(-1, 1, p)
        burst[:p] = lfilter([bright, 1 - bright], [1], burst[:p])
        a = np.zeros(p + 2)
        a[0], a[p], a[p + 1] = 1, -damp, -damp
        return lfilter([1], a, burst) * env(n, 0.001, 1.0, length, 0.02)
    return cached(("ks", m, length, damp, bright), make)


def lead(m, length, wave="saw", cutoff=4000, vib=0.005):
    n = int((length + 0.08) * SR)
    t = tt(n)
    v = 1 + vib * np.sin(2 * np.pi * 5.8 * t) * np.minimum(1, t / 0.2)
    ph = np.cumsum(hz(m) * v) / SR
    if wave == "saw":
        raw = 2 * ((ph + rng.random()) % 1) - 1
        raw = raw + 0.5 * (2 * ((ph * 2.005) % 1) - 1)  # slight octave layer
    elif wave == "square":
        raw = np.where((ph % 1) < 0.5, 0.5, -0.5)
    else:  # pulse 25 %
        raw = np.where((ph % 1) < 0.25, 0.5, -0.5)
    e = np.minimum(1, t / 0.01) * (0.75 + 0.25 * np.exp(-t / 0.1)) * np.clip((length + 0.08 - t) / 0.08, 0, 1)
    return lp(raw, cutoff) * e


def chop(m, length=0.2):
    """Vocal-like 'ah' chop: a saw through vowel formants."""
    def make():
        n = int((length + 0.05) * SR)
        raw = saw(hz(m), n)
        s = bp(raw, 750, 3) + 0.7 * bp(raw, 1180, 3) + 0.3 * bp(raw, 2600, 4)
        return norm(s) * env(n, 0.008, 0.5, length, 0.05)
    return cached(("chop", m, length), make)


def bell(m):
    def make():
        n = int(1.2 * SR)
        t = tt(n)
        f = hz(m)
        return (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.5)
                + 0.3 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t / 0.1)) * np.minimum(1, t / 0.001)
    return cached(("bell", m), make)


# --------------------------------------------------------------------- mix --
class Mix:
    def __init__(self, beat):
        self.beat = beat
        self.dry = np.zeros((2, N))
        self.pump = np.zeros((2, N))
        self.verb = np.zeros(N)
        self.dly = np.zeros(N)
        self.kicks = []
        self.curve = [(0, 1.0)]

    def at(self, b):
        return int(round(b * self.beat * SR))

    def add(self, sig, b, gain=1.0, pan=0.0, bus="pump", verb=0.0, delay=0.0):
        i = self.at(b)
        if i < 0:
            sig = sig[..., -i:]
            i = 0
        if i >= N:
            return
        if sig.ndim == 1:
            st = np.vstack([sig * math.sqrt((1 - pan) / 2), sig * math.sqrt((1 + pan) / 2)])
        else:
            st = sig
        st = st[:, : N - i] * gain
        (self.dry if bus == "dry" else self.pump)[:, i:i + st.shape[1]] += st
        mono = st.mean(0)
        if verb:
            self.verb[i:i + len(mono)] += mono * verb
        if delay:
            self.dly[i:i + len(mono)] += mono * delay

    def kick(self, sig, b, gain=1.0):
        self.add(sig, b, gain, bus="dry")
        self.kicks.append(self.at(b))

    def render(self, depth=0.55):
        e = np.ones(N)
        n = int(0.35 * SR)
        t = tt(n)
        g = 1 - depth * np.minimum(1, t / 0.004) * np.exp(-t / 0.1)
        for k in self.kicks:
            m = min(n, N - k)
            e[k:k + m] = np.minimum(e[k:k + m], g[:m])
        out = self.dry + self.pump * e
        # section dynamics: verses sit back so the drops hit harder
        xs = [self.at(b) for b, _ in self.curve]
        out *= np.interp(np.arange(N), xs, [g for _, g in self.curve])
        # reverb: two decorrelated noise tails
        ir_n = int(1.8 * SR)
        it = tt(ir_n)
        for ch in (0, 1):
            ir = lfilter([0.3], [1, -0.6], rng.standard_normal(ir_n)) * np.exp(-it / 0.5)
            w = fftconvolve(self.verb, ir)[:N]
            out[ch] += norm(w) * 0.12 * (np.abs(self.verb).max() > 0)
        # dotted-eighth ping-pong delay
        d = lp(self.dly, 5000)
        for k in range(1, 5):
            s = int(k * 0.75 * self.beat * SR)
            out[k % 2, s:] += d[: N - s] * 0.42 ** k
        out = np.vstack([hp(out[0], 30), hp(out[1], 30)])
        out /= np.abs(out).max()
        out = np.tanh(out * 1.8) / np.tanh(1.8)
        fn = int(0.3 * SR)
        out[:, -fn:] *= np.linspace(1, 0, fn)
        return out * 0.89


# ------------------------------------------------------------------- plan --
class Plan:
    """Section boundaries, in beats, for a given drop beat D (beat at 30.8 s)."""

    def __init__(self, drop_beat):
        self.D = drop_beat
        self.beat = 30.8 / drop_beat
        b = lambda s: s / self.beat
        self.V = int(round(b(7.7) / 4)) * 4
        self.B = drop_beat - 16
        self.S = round(b(41.4) * 2) / 2
        self.K = math.ceil(self.S / 4) * 4 + 8            # breakdown ends
        self.F = int(round(b(51.2)))                        # final chorus
        self.E = int((59.8 - 1.15) / self.beat)             # final chord
        self.bpm = 60 / self.beat


class Style:
    prog, dom, bass_root = [], None, {}
    tones = {}

    def __init__(self, plan, mix):
        self.p, self.m = plan, mix

    def chord_at(self, beat):
        p = self.p
        if p.F - 2 <= beat < p.F:
            return self.dom
        if beat >= p.F:
            return self.prog[int((beat - p.F) // 4) % 4]
        return self.prog[int(beat // 4) % 4]

    def ladder(self, ch, lo=69, hi=93):
        return sorted({t + o for t in self.tones[ch] for o in (0, 12, 24) if lo <= t + o <= hi})

    def run(self, b0, b1, parts, section):
        b, k = b0, 0
        while b < b1:
            for name in parts:
                getattr(self, name)(b, min(b + 4, b1), k, section)
            b += 4
            k += 1

    def ev(self, b, end, offs):
        return [b + o for o in offs if b + o < end]

    def hook(self, b, end, k, rhythm_a, rhythm_b, voice):
        """Two-bar call / response hook on chord tones."""
        rh = rhythm_a if k % 2 == 0 else rhythm_b
        for off, ln, deg in rh:
            if b + off < end:
                lad = self.ladder(self.chord_at(b + off))
                voice(lad[min(deg, len(lad) - 1)], b + off, ln)

    # shared transitions
    def build_fx(self, start, end, roll):
        m = self.m
        m.add(riser((end - start) * m.beat), start, 0.32, verb=0.2)
        steps = np.concatenate([np.arange(end - 8, end - 2, 0.5), np.arange(end - 2, end, 0.25)])
        for i, s in enumerate(steps):
            m.add(roll(), s, 0.2 + 0.5 * i / len(steps), bus="dry", pan=0.05 * ((-1) ** i))
        rc = crash()[::-1][: int(1.5 * m.beat * SR)]
        m.add(rc, end - len(rc) / (m.beat * SR), 0.35, bus="dry")

    def hit(self, b):
        m = self.m
        m.add(crash(), b, 0.55, bus="dry", verb=0.3)
        m.add(impact(), b, 0.6, bus="dry")

    def arrange(self):
        p = self.p
        A = self.sections()
        self.run(0, p.V, A["intro"], "intro")
        half = p.V + ((p.B - p.V) // 8) * 4
        self.run(p.V, half, A["verse"], "verse")
        self.run(half, p.B, A["verse2"], "verse")
        self.run(p.B, p.D, A["build"], "build")
        self.build_fx(p.B + 4, p.D, self.roll_sound)
        self.hit(p.D)
        self.run(p.D, p.S, A["drop"], "drop")
        self.stop(p.S)
        self.run(p.K - 8, p.K, A["breakdown"], "breakdown")
        self.run(p.K, p.F - 2, A["build2"], "build2")
        self.build_fx(p.K + 2, p.F, self.roll_sound)
        self.hit(p.F)
        self.run(p.F, p.E, A["final"], "final")
        self.ending(p.E)
        self.m.curve = [(0, 1.0), (p.V - 0.01, 1.0), (p.V, 0.7), (p.B, 0.7), (p.D - 0.01, 0.95),
                        (p.D, 1.0), (p.S, 1.0), (p.S + 0.01, 0.85), (p.K, 0.75),
                        (p.F - 0.01, 0.95), (p.F, 1.0), (p.E + 10, 1.0)]


# =================================================================== DISCO ==
class Disco(Style):
    drop_beat = 64  # ~124.7 BPM
    prog = ["Dm7", "G7", "Cmaj7", "Am7"]
    dom = "G7"
    tones = {"Dm7": [62, 65, 69, 72], "G7": [67, 71, 74, 77], "Cmaj7": [60, 64, 67, 71], "Am7": [57, 60, 64, 67]}
    bass_root = {"Dm7": 38, "G7": 43, "Cmaj7": 36, "Am7": 45}
    roll_sound = staticmethod(snare)

    def sections(self):
        return {
            "intro": ["guitar", "hats", "claps", "pads"],
            "verse": ["kick4", "claps", "hats", "bass", "guitar"],
            "verse2": ["kick4", "claps", "hats", "bass", "guitar", "stabs"],
            "build": ["kick4", "bass", "guitar", "hats"],
            "drop": ["kick4", "claps", "hats16", "openhat", "bass", "guitar", "stabs", "melody"],
            "breakdown": ["pads", "guitar"],
            "build2": ["kick4", "bass", "guitar", "pads", "hats"],
            "final": ["kick4", "claps", "hats16", "openhat", "bass", "guitar", "stabs", "melody"],
        }

    def kick4(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1, 2, 3)):
            self.m.kick(kick(), x, 0.95)

    def claps(self, b, end, k, s):
        for x in self.ev(b, end, (1, 3)):
            self.m.add(snare(), x, 0.55, bus="dry", verb=0.2)

    def hats(self, b, end, k, s):
        for x in self.ev(b, end, (0.5, 1.5, 2.5, 3.5)):
            self.m.add(hat(), x, 0.45, pan=0.3)

    def hats16(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, np.arange(0, 4, 0.25))):
            self.m.add(hat(), x, 0.22 if i % 2 == 0 else 0.32, pan=0.3)

    def openhat(self, b, end, k, s):
        for x in self.ev(b, end, (0.5, 1.5, 2.5, 3.5)):
            self.m.add(hat(True), x, 0.35, pan=-0.25)

    def bass(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, np.arange(0, 4, 0.5))):
            r = self.bass_root[self.chord_at(x)]
            m = r + (12 if i % 2 else 0)
            self.m.add(pluck_synth(m, 0.22, cutoff=700, bright=0.04, decay=0.18), x, 0.6)

    def guitar(self, b, end, k, s):
        pat = "x.xx.x.xx.xx.x.x"  # 16th-note funk chops
        for i, c in enumerate(pat):
            x = b + i * 0.25
            if c == "x" and x < end:
                ch = self.tones[self.chord_at(x)]
                acc = 1.0 if i % 4 == 2 else 0.7
                for j, n in enumerate((ch[1] + 12, ch[2] + 12, ch[3] + 12)):
                    self.m.add(ks(n, 0.13, 0.47, 0.75), x + j * 0.006 / self.m.beat, 0.2 * acc, pan=0.45)

    def stabs(self, b, end, k, s):
        for x in self.ev(b, end, (0, 2.5)):
            ch = [t + 12 for t in self.tones[self.chord_at(x)]]
            self.m.add(supersaw(ch, 0.3, cutoff=4500, decay=0.12, sustain=0.3), x, 0.5, verb=0.25)

    def pads(self, b, end, k, s):
        ch = [t + 12 for t in self.tones[self.chord_at(b)]]
        ln = (min(b + 4, end) - b) * self.m.beat
        self.m.add(supersaw(ch, ln, cutoff=2500, a=0.3, rel=0.4), b, 0.45, verb=0.3)

    def melody(self, b, end, k, s):
        A = [(0, .5, 3), (.75, .25, 4), (1, .5, 5), (1.5, 1, 4), (3, .5, 3), (3.5, .5, 2)]
        B = [(0, .75, 5), (1, .5, 6), (1.5, .5, 5), (2, 1.5, 3), (3.5, .5, 4)]

        def voice(m, x, ln):
            self.m.add(lead(m, ln * self.m.beat, "saw", 3500), x, 0.2, pan=-0.1, verb=0.2, delay=0.25)
            self.m.add(lead(m + 12, ln * self.m.beat, "square", 5000), x, 0.06, pan=0.2)
        self.hook(b, end, k, A, B, voice)

    def stop(self, b):
        ch = [t + 12 for t in self.tones[self.chord_at(b - 1)]]
        self.m.add(supersaw(ch, 0.4, cutoff=5000, decay=0.2, sustain=0.2), b, 0.6, bus="dry", verb=0.5)
        self.m.add(snare(), b, 0.6, bus="dry", verb=0.5)
        self.m.add(crash(), b, 0.35, bus="dry", verb=0.4)

    def ending(self, b):
        self.m.kick(kick(), b, 1.0)
        self.m.add(crash(), b, 0.5, bus="dry", verb=0.4)
        self.m.add(supersaw([60, 64, 67, 71, 74], 1.2, cutoff=4000, decay=0.6, sustain=0.4, rel=0.3), b, 0.7, bus="dry", verb=0.5)
        self.m.add(pluck_synth(36, 1.0, cutoff=500, decay=0.6), b, 0.7, bus="dry")


# ================================================================ SYNTHPOP ==
class SynthPop(Style):
    drop_beat = 56  # ~109 BPM
    prog = ["F", "C", "G", "Am"]
    dom = "G"
    tones = {"F": [65, 69, 72, 77], "C": [60, 64, 67, 72], "G": [62, 67, 71, 74], "Am": [57, 64, 69, 72]}
    bass_root = {"F": 41, "C": 36, "G": 43, "Am": 45}
    roll_sound = staticmethod(snare)

    def sections(self):
        return {
            "intro": ["arp", "padsoft"],
            "verse": ["kickA", "snare2", "hats", "bass", "arp"],
            "verse2": ["kickA", "snare2", "hats", "bass", "arp", "chops"],
            "build": ["kick4", "arp", "pad"],
            "drop": ["kickB", "snare2", "hats", "bass", "pad", "melody", "chops"],
            "breakdown": ["padsoft", "arp"],
            "build2": ["kick4", "bass", "arp", "pad", "hats"],
            "final": ["kickB", "snare2", "hats", "bass", "pad", "melody", "arp", "chops"],
        }

    def kickA(self, b, end, k, s):
        for x in self.ev(b, end, (0, 2, 2.5)):
            self.m.kick(kick(), x)

    def kickB(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1.5, 2, 3.5) if k % 2 else (0, 1.5, 2.5)):
            self.m.kick(kick(), x)

    def kick4(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1, 2, 3)):
            self.m.kick(kick(), x)

    def snare2(self, b, end, k, s):
        for x in self.ev(b, end, (1, 3)):
            self.m.add(snare(), x, 0.6, bus="dry", verb=0.35)

    def hats(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, np.arange(0, 4, 0.5))):
            self.m.add(hat(i % 2 == 1 and i == 7), x, 0.3 if i % 2 else 0.18, pan=0.3)

    def bass(self, b, end, k, s):
        for x, ln in [(o, l) for o, l in ((0, .4), (.75, .2), (1.5, .4), (2.5, .4), (3.25, .2), (3.5, .4)) if b + o < end]:
            r = self.bass_root[self.chord_at(b + x)]
            self.m.add(pluck_synth(r, ln * self.m.beat, cutoff=500, bright=0.03, decay=0.3), b + x, 0.7)

    def arp(self, b, end, k, s):
        bright = {"intro": 1200, "breakdown": 1800}.get(s, 3500)
        for i, x in enumerate(self.ev(b, end, np.arange(0, 4, 0.25))):
            lad = self.ladder(self.chord_at(x), 64, 88)
            seq = [0, 2, 1, 3, 2, 4, 3, 5]
            m = lad[seq[i % 8] % len(lad)]
            self.m.add(pluck_synth(m, 0.12, cutoff=bright, bright=0.03, decay=0.09), x, 0.18,
                       pan=0.35 if i % 2 else -0.35, delay=0.18)

    def pad(self, b, end, k, s):
        ch = self.tones[self.chord_at(b)]
        ln = (min(b + 4, end) - b) * self.m.beat
        self.m.add(supersaw(ch, ln, cutoff=5000, a=0.02, rel=0.1), b, 0.55, verb=0.2)

    def padsoft(self, b, end, k, s):
        ch = self.tones[self.chord_at(b)]
        ln = (min(b + 4, end) - b) * self.m.beat
        self.m.add(supersaw(ch, ln, cutoff=1500, a=0.4, rel=0.4), b, 0.4, verb=0.4)

    def chops(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, (0.5, 1.5, 2.75, 3.5))):
            lad = self.ladder(self.chord_at(x), 67, 84)
            self.m.add(chop(lad[(i + k) % len(lad)], 0.18), x, 0.22, pan=-0.3 if i % 2 else 0.3, verb=0.3, delay=0.15)

    def melody(self, b, end, k, s):
        A = [(0, .75, 4), (.75, .75, 4), (1.5, .5, 3), (2, .5, 4), (2.5, 1, 5), (3.5, .5, 2)]
        B = [(0, .75, 5), (.75, .75, 4), (1.5, 1.5, 2), (3, .5, 1), (3.5, .5, 2)]

        def voice(m, x, ln):
            self.m.add(lead(m, ln * self.m.beat, "pulse", 4500, 0.004), x, 0.22, verb=0.25, delay=0.3)
            self.m.add(lead(m - 12, ln * self.m.beat, "saw", 2500, 0.004), x, 0.1)
        self.hook(b, end, k, A, B, voice)

    def stop(self, b):
        self.m.add(chop(76, 0.5), b, 0.4, bus="dry", verb=0.6, delay=0.4)
        self.m.add(snare(), b, 0.6, bus="dry", verb=0.6)
        self.m.add(crash(), b, 0.3, bus="dry", verb=0.4)

    def ending(self, b):
        self.m.kick(kick(), b)
        self.m.add(crash(), b, 0.5, bus="dry", verb=0.4)
        self.m.add(supersaw([60, 64, 67, 72, 76], 1.2, cutoff=4500, decay=0.6, sustain=0.4, rel=0.3), b, 0.7, bus="dry", verb=0.5)
        self.m.add(chop(72, 0.8), b, 0.3, bus="dry", verb=0.5)
        self.m.add(pluck_synth(36, 1.0, cutoff=400, decay=0.6), b, 0.7, bus="dry")


# ================================================================ CHIPTUNE ==
class Chiptune(Style):
    drop_beat = 72  # ~140 BPM
    prog = ["C", "Am", "F", "G"]
    dom = "G"
    tones = {"C": [60, 64, 67], "Am": [57, 60, 64], "F": [60, 65, 69], "G": [59, 62, 67]}
    bass_root = {"C": 36, "Am": 33, "F": 41, "G": 43}
    roll_sound = staticmethod(chip_snare)

    def sections(self):
        return {
            "intro": ["chiparp", "hat"],
            "verse": ["chiparp", "tribass", "kick", "snare", "hat"],
            "verse2": ["chiparp", "tribass", "kick", "snare", "hat", "counter"],
            "build": ["chiparp", "tribass8", "kick4"],
            "drop": ["melody", "tribass8", "kick", "snare", "hat", "chiparpsoft"],
            "breakdown": ["chiparp", "bells"],
            "build2": ["chiparp", "tribass8", "kick4", "hat"],
            "final": ["melody", "tribass8", "kick", "snare", "hat", "chiparpsoft", "bells"],
        }

    def kick(self, b, end, k, s):
        for x in self.ev(b, end, (0, 2, 2.5)):
            self.m.kick(chip_kick(), x, 0.9)

    def kick4(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1, 2, 3)):
            self.m.kick(chip_kick(), x, 0.9)

    def snare(self, b, end, k, s):
        for x in self.ev(b, end, (1, 3)):
            self.m.add(chip_snare(), x, 0.5, bus="dry")

    def hat(self, b, end, k, s):
        for x in self.ev(b, end, np.arange(0, 4, 0.5)):
            self.m.add(chip_hat(), x, 0.4, pan=0.3)

    def _tri(self, m, ln):
        n = int(ln * SR)
        return tri(hz(m), n) * env(n, 0.002, 2.0, ln - 0.02, 0.02) * 0.6

    def tribass(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1, 2, 3)):
            r = self.bass_root[self.chord_at(x)]
            self.m.add(self._tri(r, 0.8 * self.m.beat), x, 0.8)

    def tribass8(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, np.arange(0, 4, 0.5))):
            r = self.bass_root[self.chord_at(x)] + (12 if i % 2 else 0)
            self.m.add(self._tri(r, 0.45 * self.m.beat), x, 0.8)

    def _arp_note(self, ch, x, ln, gain, octave=12):
        """Classic chip arpeggio: cycle the chord tones every 40 ms."""
        tones = [t + octave for t in self.tones[ch]]
        n = int(ln * SR)
        seg = int(0.04 * SR)
        f = np.repeat([hz(tones[i % 3]) for i in range(n // seg + 1)], seg)[:n]
        ph = np.cumsum(f) / SR
        s = np.where((ph % 1) < 0.25, 0.5, -0.5) * env(n, 0.002, 0.5, ln - 0.03, 0.03)
        self.m.add(s, x, gain, pan=-0.3)

    def chiparp(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1.5, 3)):
            self._arp_note(self.chord_at(x), x, 1.2 * self.m.beat, 0.22)

    def chiparpsoft(self, b, end, k, s):
        for x in self.ev(b, end, (0, 1.5, 3)):
            self._arp_note(self.chord_at(x), x, 1.2 * self.m.beat, 0.1, octave=0)

    def counter(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, (0.5, 1, 2.5, 3.5))):
            lad = self.ladder(self.chord_at(x), 72, 91)
            n = int(0.15 * SR)
            self.m.add(square(hz(lad[(i * 2 + k) % len(lad)]), n, 0.125) * env(n, 0.001, 0.08), x, 0.18, pan=0.3)

    def bells(self, b, end, k, s):
        for i, x in enumerate(self.ev(b, end, (0, 0.75, 1.5, 2.5, 3))):
            lad = self.ladder(self.chord_at(x), 79, 96)
            self.m.add(bell(lad[(i + k) % len(lad)]), x, 0.12, pan=0.4, verb=0.3)

    def melody(self, b, end, k, s):
        A = [(0, .5, 2), (.5, .5, 3), (1, .5, 4), (1.5, .5, 5), (2, 1, 4), (3, .5, 3), (3.5, .5, 2)]
        B = [(0, 1, 5), (1, .5, 6), (1.5, .5, 5), (2, .75, 4), (2.75, .75, 2), (3.5, .5, 3)]

        def voice(m, x, ln):
            sig = lead(m, ln * self.m.beat * 0.9, "square", 9000, 0.008)
            self.m.add(sig, x, 0.22, pan=0.1)
            self.m.add(sig, x + 0.5, 0.08, pan=-0.4)  # classic chip echo channel
        self.hook(b, end, k, A, B, voice)

    def coin(self, b):
        for j, m in enumerate((83, 88)):
            n = int((0.08 if j == 0 else 0.4) * SR)
            self.m.add(square(hz(m), n, 0.5) * env(n, 0.001, 0.25), b + j * 0.08 / self.m.beat, 0.3, bus="dry", verb=0.2)

    def hit(self, b):
        super().hit(b)
        self.coin(b)

    def stop(self, b):
        n = int(0.5 * SR)
        t = tt(n)
        f = 900 * np.exp(-t / 0.12) + 80  # "pew" drop
        pew = np.where(((np.cumsum(f) / SR) % 1) < 0.5, 0.5, -0.5) * env(n, 0.001, 0.2)
        self.m.add(pew, b, 0.35, bus="dry", verb=0.3)
        self.m.add(chip_snare(), b, 0.5, bus="dry")

    def ending(self, b):
        self.m.kick(chip_kick(), b)
        self.m.add(crash(), b, 0.3, bus="dry", verb=0.3)
        for j, m in enumerate((72, 76, 79, 84)):
            n = int(1.0 * SR)
            self.m.add(square(hz(m), n, 0.25) * env(n, 0.002, 0.45), b + j * 0.06 / self.m.beat, 0.16, bus="dry", verb=0.4)
        n = int(1.0 * SR)
        self.m.add(tri(hz(36), n) * env(n, 0.002, 0.5), b, 0.7, bus="dry")
        self.coin(b + 1)


STYLES = {"disco": Disco, "synthpop": SynthPop, "chiptune": Chiptune}


def main():
    name, out_path = sys.argv[1], sys.argv[2]
    cls = STYLES[name]
    plan = Plan(cls.drop_beat)
    mix = Mix(plan.beat)
    cls(plan, mix).arrange()
    out = mix.render()
    pcm = (out.T * 32767).astype(np.int16)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"{name}: {plan.bpm:.1f} BPM, drop {plan.D}, stop {plan.S}, final {plan.F} "
          f"({plan.F * plan.beat:.2f}s), end {plan.E} ({plan.E * plan.beat:.2f}s) -> {out_path}")


if __name__ == "__main__":
    main()
