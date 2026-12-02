import math
import sys
import time

import numpy as np
from PIL import Image

SEED = 5
TIME_SCALE = 1.0
TICK_MS = 10
WIN_FRAC = 0.92
LOOP = False

KEYS = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0, 0.00, 0.00],
    [3.0, 0.22, 0.14, 0.00, 0.0, 0.06, 0.00],
    [6.5, 0.46, 0.28, 0.00, 0.0, 0.26, 0.00],
    [10.5, 0.66, 0.46, 0.04, 0.0, 0.50, 0.30],
    [16.0, 0.82, 0.70, 0.50, 0.0, 0.74, 0.55],
    [24.0, 1.00, 1.00, 1.00, 0.0, 1.00, 1.00],
    [30.0, 1.00, 1.00, 1.00, 0.0, 1.00, 1.00],
    [39.0, 0.98, 0.85, 0.55, 1.0, 0.92, 0.00],
    [45.0, 0.98, 0.85, 0.55, 1.0, 0.90, 0.00],
])
T_END = float(KEYS[-1, 0])

# Katmanlı toprak, kök, taş ve yüzey dokusu paletleri
DEEP_SOIL_PAL = [(18, 15, 16), (28, 22, 21), (40, 31, 27), (54, 41, 34)]
TOP_SOIL_PAL = [(46, 32, 22), (68, 47, 32), (92, 65, 43), (114, 82, 54), (78, 58, 42)]
ROOT_PAL = [(82, 56, 38), (104, 72, 48), (64, 44, 30)]
PEBBLE_PAL = [(56, 54, 56), (82, 78, 76), (106, 98, 92), (42, 40, 42)]
MOSS_PAL = [(28, 54, 30), (42, 74, 36), (58, 92, 44)]
SOIL_RIM_PAL = [(126, 94, 64), (104, 78, 54), (86, 88, 62)]

# Şakayık gövdesi, filiz kını ve yaprak paletleri
STEM_PAL = [(34, 66, 32), (52, 92, 42), (72, 118, 52), (112, 64, 54)]
STEM_WILT = [(108, 82, 58), (86, 62, 46), (124, 96, 68)]
SHEATH_PAL = [(118, 54, 48), (94, 68, 42), (72, 88, 44), (138, 68, 56)]
LEAF_PAL = [(24, 58, 28), (40, 88, 40), (60, 118, 50), (84, 142, 66)]
SEPAL_PAL = [(28, 64, 30), (46, 94, 42), (68, 118, 52), (128, 58, 64)]
LEAF_WILT = [(118, 88, 58), (94, 68, 48), (134, 104, 72)]
RIB_PAL = [(122, 175, 98), (154, 202, 122)]

# Katmerli şakayık taç yaprak, fırfır kenar ve solma paletleri
WILT_PAL = [(132, 68, 86), (108, 54, 70), (122, 76, 72), (96, 60, 56), (78, 48, 46)]
RIM_PAL = [(255, 224, 234), (255, 200, 218), (255, 238, 244)]
HI_PAL = [(255, 240, 246), (255, 212, 228)]
GOLD_PAL = [(255, 218, 105), (255, 238, 160), (250, 185, 75)]
STAMEN_PAL = [(255, 225, 110), (255, 195, 65), (245, 160, 50), (255, 242, 175)]
STAMEN_WILT = [(130, 98, 68), (110, 82, 58)]

# Dıştan içe 7 katmanlı dolgun şakayık yapısı
LAYERS = [
    dict(n=10, ac=0.52, ao=1.42, kc=-1.05, ko=0.55, L=0.98, wc=0.38, wo=0.66, d=620, off=0.00, rf=0.75, yoff=0.00,
         pal=[(255, 195, 214), (244, 142, 176), (222, 95, 142), (188, 54, 106), (150, 32, 82)]),
    dict(n=9, ac=0.44, ao=1.18, kc=-1.10, ko=0.18, L=0.94, wc=0.36, wo=0.62, d=580, off=0.35, rf=0.85, yoff=0.02,
         pal=[(255, 206, 222), (248, 152, 184), (228, 104, 148), (195, 60, 112)]),
    dict(n=9, ac=0.36, ao=0.95, kc=-1.15, ko=-0.18, L=0.88, wc=0.34, wo=0.56, d=520, off=0.15, rf=0.95, yoff=0.04,
         pal=[(255, 214, 228), (250, 162, 192), (232, 114, 156), (198, 68, 118)]),
    dict(n=8, ac=0.28, ao=0.74, kc=-1.18, ko=-0.48, L=0.80, wc=0.31, wo=0.50, d=480, off=0.55, rf=1.05, yoff=0.06,
         pal=[(255, 220, 233), (252, 172, 198), (236, 122, 162), (202, 74, 122)]),
    dict(n=7, ac=0.20, ao=0.55, kc=-1.22, ko=-0.72, L=0.72, wc=0.28, wo=0.45, d=440, off=0.25, rf=1.15, yoff=0.08,
         pal=[(255, 226, 238), (252, 180, 205), (238, 132, 170), (205, 82, 128)]),
    dict(n=6, ac=0.14, ao=0.38, kc=-1.25, ko=-0.92, L=0.62, wc=0.25, wo=0.38, d=400, off=0.70, rf=1.20, yoff=0.10,
         pal=[(255, 232, 242), (254, 188, 212), (240, 140, 176), (210, 90, 134)]),
    dict(n=5, ac=0.08, ao=0.22, kc=-1.28, ko=-1.08, L=0.50, wc=0.22, wo=0.32, d=360, off=0.40, rf=1.25, yoff=0.12,
         pal=[(255, 238, 246), (255, 196, 218), (242, 148, 182)]),
]

# Gövdede 2 ana yaprak dalı (her biri 3 parçalı şakayık yaprağı açar)
LEAF_DEFS = [
    (0.28, +1, 0.90, 0.54, -0.68),
    (0.50, -1, 0.78, 0.62, -0.64),
]

_OFF = sorted(((dx, dy) for dy in range(-3, 4) for dx in range(-3, 4) if dx * dx + dy * dy <= 9),
              key=lambda p: (p[0] ** 2 + p[1] ** 2, p))
OFF = np.array(_OFF, np.int32)
D2 = (OFF ** 2).sum(1)


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sinc(x):
    return np.sinc(x / np.pi)


def profile(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** 0.75) ** 0.85


def peony_profile(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** 0.50) ** 0.45


def peony_leaflet_profile(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** 0.72) ** 0.82


def palette_pick(rng, pal, g, spread=0.55, jitter=0.07):
    pal = np.asarray(pal, np.float32)
    g = np.asarray(g, np.float32)
    x = np.clip(g, 0, 1) * (len(pal) - 1) + rng.normal(0, spread, g.shape)
    idx = np.clip(np.rint(x), 0, len(pal) - 1).astype(int)
    return (pal[idx] * (1 + rng.normal(0, jitter, (len(idx), 1)))).astype(np.float32)


def area_u(rng, n, prof_fn=profile):
    out = np.empty(0)
    while out.size < n:
        u = rng.random(n * 3)
        out = np.concatenate([out, u[rng.random(n * 3) < prof_fn(u)]])
    return out[:n]


def sample_v(rng, n, rim=0.14):
    v = rng.uniform(-1, 1, n)
    r = rng.random(n) < rim
    v[r] = np.sign(v[r]) * rng.uniform(0.88, 1.0, int(r.sum()))
    return v


def permute(d, rng):
    n = len(next(iter(d.values())))
    p = rng.permutation(n)
    return {k: v[p] for k, v in d.items()}


def cat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def splat(canvas, x, y, col, rad, nmax=13):
    H, W = canvas.shape[:2]
    xi = np.rint(x).astype(np.int32)
    yi = np.rint(y).astype(np.int32)
    off = OFF[:nmax]
    xs = xi[:, None] + off[None, :, 0]
    ys = yi[:, None] + off[None, :, 1]
    m = (D2[None, :nmax] <= (rad * rad)[:, None] + 0.01) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    rows = np.nonzero(m)[0]
    canvas[ys[m], xs[m]] = col[rows]


class Batch:
    def __init__(self):
        self.p = []

    def add(self, x, y, col, rad, z):
        if len(x):
            self.p.append((x, y, col, rad, z))

    def draw(self, canvas):
        if not self.p:
            return
        x, y, col, rad, z = [np.concatenate([q[i] for q in self.p]) for i in range(5)]
        o = np.argsort(z, kind="stable")
        c = np.clip(col[o], 0, 255).astype(np.uint8)
        splat(canvas, x[o], y[o], c, rad[o])


def state(t):
    t = float(min(max(t, 0.0), T_END))
    ts = KEYS[:, 0]
    i = min(max(int(np.searchsorted(ts, t, side="right")) - 1, 0), len(KEYS) - 2)
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    p0 = KEYS[max(i - 1, 0), 1:]
    p1 = KEYS[i, 1:]
    p2 = KEYS[i + 1, 1:]
    p3 = KEYS[min(i + 2, len(KEYS) - 1), 1:]
    v = 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
               + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
    return np.clip(v, 0, 1)


def bez(P, s):
    P0, P1, P2, P3 = P
    q = 1 - s
    x = q ** 3 * P0[0] + 3 * q * q * s * P1[0] + 3 * q * s * s * P2[0] + s ** 3 * P3[0]
    y = q ** 3 * P0[1] + 3 * q * q * s * P1[1] + 3 * q * s * s * P2[1] + s ** 3 * P3[1]
    dx = 3 * q * q * (P1[0] - P0[0]) + 6 * q * s * (P2[0] - P1[0]) + 3 * s * s * (P3[0] - P2[0])
    dy = 3 * q * q * (P1[1] - P0[1]) + 6 * q * s * (P2[1] - P1[1]) + 3 * s * s * (P3[1] - P2[1])
    return x, y, dx, dy


def mixcol(live, wilt, w):
    return live + (wilt - live) * w[:, None]


class Plant:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.rng = np.random.default_rng(SEED)
        self.cx = W / 2
        self.y0 = H * 0.80
        self.Ls = H * 0.37
        self.Lf = H * 0.245
        self.build_soil()
        self.build_stem()
        self.build_sepals()
        self.build_head()
        self.build_stamens()
        self.build_leaves()
        self.build_fx()

    def surface(self, x):
        H, W = self.H, self.W
        slope = 0.018 * H * np.tanh((x - self.cx) / (0.28 * W))
        left_shelf = 0.026 * H * np.exp(-((x - (self.cx - 0.14 * W)) / (0.13 * W)) ** 2)
        right_knoll = 0.020 * H * np.exp(-((x - (self.cx + 0.17 * W)) / (0.15 * W)) ** 2)
        cleft = 0.010 * H * np.exp(-((x - self.cx) / (0.045 * W)) ** 2)
        micro = 0.004 * H * np.sin(x * 0.042 + 0.6) + 0.002 * H * np.cos(x * 0.11)
        return self.y0 + slope - left_shelf - right_knoll + cleft - micro

    def build_soil(self):
        W, H, rng = self.W, self.H, self.rng
        self.base = np.zeros((H, W, 3), np.uint8)

        n_deep = 24000
        x1 = rng.uniform(0, W, n_deep)
        d1 = (0.02 + 0.15 * (rng.random(n_deep) ** 1.25)) * H
        y1 = self.surface(x1) + d1
        depth1 = d1 / (0.17 * H)
        edge1 = np.clip(np.minimum(x1, W - x1) / (0.20 * W), 0, 1) ** 0.9
        strata = 0.5 + 0.5 * np.sin(y1 * 0.14 + np.sin(x1 * 0.03) * 2.2)
        b1 = ((1 - depth1) ** 0.9) * edge1 * (0.45 + 0.40 * strata + 0.25 * rng.random(n_deep))
        c1 = palette_pick(rng, DEEP_SOIL_PAL, strata * 0.7 + rng.random(n_deep) * 0.3, spread=0.8) * b1[:, None]
        splat(self.base, x1, y1, np.clip(c1, 0, 255).astype(np.uint8), rng.choice([1.0, 1.5, 2.0], n_deep))

        rx_all, ry_all, rc_all = [], [], []
        for _ in range(26):
            sx = self.cx + rng.normal(0, 0.18 * W)
            sy = self.surface(sx) + rng.uniform(0.015, 0.055) * H
            P_root = (
                (sx, sy),
                (sx + rng.normal(0, 0.05 * W), sy + 0.035 * H),
                (sx + rng.normal(0, 0.08 * W), sy + 0.075 * H),
                (sx + rng.normal(0, 0.11 * W), sy + 0.115 * H),
            )
            sr = np.linspace(0, 1, 95)
            rx, ry, _, _ = bez(P_root, sr)
            rx += rng.normal(0, 0.8, len(sr))
            ry += rng.normal(0, 0.6, len(sr))
            r_fade = (1.0 - sr * 0.75) * (np.clip(np.minimum(rx, W - rx) / (0.20 * W), 0, 1) ** 0.9)
            rc = palette_pick(rng, ROOT_PAL, sr, spread=0.5) * r_fade[:, None]
            rx_all.append(rx)
            ry_all.append(ry)
            rc_all.append(rc)
        splat(self.base, np.concatenate(rx_all), np.concatenate(ry_all),
              np.clip(np.concatenate(rc_all), 0, 255).astype(np.uint8), np.ones(len(np.concatenate(rx_all))))

        n_top = 15000
        x2 = rng.uniform(0.04 * W, 0.96 * W, n_top)
        d2 = (rng.random(n_top) ** 1.8) * 0.065 * H
        y2 = self.surface(x2) + d2
        edge2 = np.clip(np.minimum(x2, W - x2) / (0.20 * W), 0, 1) ** 0.85
        clump = 0.5 + 0.5 * np.cos(x2 * 0.08 - y2 * 0.06)
        b2 = ((1 - d2 / (0.065 * H)) ** 0.7) * edge2 * (0.55 + 0.35 * clump + 0.25 * rng.random(n_top))
        c2 = palette_pick(rng, TOP_SOIL_PAL, (1 - d2 / (0.065 * H)) * 0.7 + rng.random(n_top) * 0.3, spread=0.8) * b2[:, None]
        splat(self.base, x2, y2, np.clip(c2, 0, 255).astype(np.uint8), rng.choice([1.0, 1.5], n_top, p=[0.6, 0.4]))

        nm = 1600
        mx = self.cx + rng.choice([-1, 1], nm) * rng.uniform(0.05, 0.26, nm) * W
        my = self.surface(mx) + rng.random(nm) * 0.012 * H
        m_edge = np.clip(np.minimum(mx, W - mx) / (0.20 * W), 0, 1) ** 0.85
        m_col = palette_pick(rng, MOSS_PAL, rng.random(nm), spread=0.6) * (0.6 + 0.4 * rng.random(nm))[:, None] * m_edge[:, None]
        splat(self.base, mx, my, np.clip(m_col, 0, 255).astype(np.uint8), rng.choice([1.0, 1.5], nm, p=[0.65, 0.35]))

        k = 190
        px = rng.uniform(0.08 * W, 0.92 * W, k)
        py = self.surface(px) + (rng.random(k) ** 1.4) * 0.11 * H
        p_depth = (py - self.surface(px)) / (0.11 * H)
        pc = palette_pick(rng, PEBBLE_PAL, rng.random(k), spread=0.65)
        p_fade = (np.clip(np.minimum(px, W - px) / (0.20 * W), 0, 1) ** 0.85) * (1.0 - 0.55 * np.clip(p_depth, 0, 1))
        splat(self.base, px, py, np.clip(pc * p_fade[:, None], 0, 255).astype(np.uint8),
              rng.choice([1.5, 2.5, 3.0], k, p=[0.4, 0.4, 0.2]), nmax=29)

        nr = 1500
        rx_rim = rng.uniform(0.08 * W, 0.92 * W, nr)
        ry_rim = self.surface(rx_rim) + rng.normal(0, 1.1, nr)
        r_edge = np.clip(np.minimum(rx_rim, W - rx_rim) / (0.20 * W), 0, 1) ** 0.9
        r_col = palette_pick(rng, SOIL_RIM_PAL, rng.random(nr), spread=0.6) * (0.55 + 0.45 * rng.random(nr))[:, None] * r_edge[:, None]
        splat(self.base, rx_rim, ry_rim, np.clip(r_col, 0, 255).astype(np.uint8), np.ones(nr))

        m = 620
        ox = rng.normal(0, 0.024 * W, m)
        sgn = np.where(ox >= 0, 1.0, -1.0)
        x_start = self.cx + ox
        dx_push = sgn * (0.012 + 0.055 * (rng.random(m) ** 0.8)) * W
        x_end = x_start + dx_push
        self.clods = dict(
            x0=x_start,
            y0=self.surface(x_start) + rng.uniform(-0.002, 0.008, m) * H,
            dx=dx_push,
            y_end=self.surface(x_end) - rng.uniform(0.001, 0.007, m) * H,
            arc=H * (0.012 + 0.032 * (rng.random(m) ** 1.6)),
            t0=rng.uniform(0.15, 2.4, m),
            dur=rng.uniform(1.5, 2.8, m),
            front=rng.random(m) < 0.55,
            col=(palette_pick(rng, TOP_SOIL_PAL, rng.uniform(0.2, 1.0, m), spread=0.7) * 0.95).astype(np.float32),
            rad=rng.choice([1.0, 1.5, 2.0], m, p=[0.35, 0.45, 0.20]),
        )

    def build_stem(self):
        rng, n = self.rng, 4000
        s = rng.random(n)
        lat = rng.uniform(-1, 1, n)
        rim = rng.random(n) < 0.18
        lat[rim] = np.sign(lat[rim]) * rng.uniform(0.85, 1.0, int(rim.sum()))
        live = palette_pick(rng, STEM_PAL[:3], s * 0.75 + rng.random(n) * 0.25)
        tint = (rng.random(n) < 0.24) & ((s < 0.30) | (s > 0.80))
        live[tint] = np.asarray(STEM_PAL[3], np.float32) * (1 + rng.normal(0, 0.08, (int(tint.sum()), 1)))
        self.stem = permute(dict(
            s=s, lat=lat, live=live,
            wilt=palette_pick(rng, STEM_WILT, rng.random(n), spread=0.8),
            rn=rng.random(n), rad=rng.choice([1.0, 1.5, 2.0], n, p=[0.35, 0.45, 0.2])), rng)

        parts = []
        d_sh = 130
        sh_defs = [
            (+1, 0.65, 0.045, 0.02),
            (-1, 0.62, 0.042, 0.03),
            (+1, 0.42, 0.036, 0.07),
            (-1, 0.40, 0.034, 0.08),
        ]
        for side, ang, slen, s_pos in sh_defs:
            u = area_u(rng, d_sh, profile)
            v = sample_v(rng, d_sh, 0.15)
            f = lambda val: np.full(d_sh, val, np.float32)
            parts.append(dict(
                side=f(side), ang=f(ang), slen=f(slen), s_pos=f(s_pos),
                u=u.astype(np.float32), v=v.astype(np.float32),
                live=palette_pick(rng, SHEATH_PAL, u, spread=0.6),
                wilt=palette_pick(rng, STEM_WILT, rng.random(d_sh), spread=0.7),
                rad=rng.choice([1.0, 1.5], d_sh, p=[0.6, 0.4]),
            ))
        self.sheaths = permute(cat(parts), rng)

    def ctrl(self, L, wilt, sway, arch):
        cx = self.cx
        y_base = self.surface(cx) + 4.0
        P0 = (cx, y_base)
        P1 = (cx - 0.045 * L * (1 - wilt) - 0.035 * L * arch + 0.02 * L * wilt,
              y_base - 0.34 * L)
        P2 = (cx + 0.04 * L * (1 - wilt) + 0.045 * L * arch + 0.08 * L * wilt + sway * 0.5,
              y_base - L * (0.74 + 0.30 * wilt))
        P3 = (cx + sway + 0.32 * L * wilt + 0.055 * L * arch,
              y_base - L * (1.0 - 0.15 * wilt))
        return P0, P1, P2, P3

    def build_sepals(self):
        rng = self.rng
        parts = []
        n_sep, d = 5, 290
        for i in range(n_sep):
            th = 2 * math.pi * i / n_sep + 0.30 + rng.normal(0, 0.08)
            u, v = area_u(rng, d, peony_profile), sample_v(rng, d, 0.15)
            live = palette_pick(rng, SEPAL_PAL, 0.15 + 0.80 * u + rng.normal(0, 0.10, d))
            f = lambda val: np.full(d, val, np.float32)
            parts.append(dict(
                th=f(th), u=u.astype(np.float32), v=v.astype(np.float32),
                ac=f(0.58), ao=f(1.85), kc=f(-1.12), ko=f(0.85),
                L=f(0.95 * rng.uniform(0.95, 1.05)), wc=f(0.36), wo=f(0.38),
                live=live, wilt=palette_pick(rng, LEAF_WILT, rng.random(d), spread=0.7),
                rad=rng.choice([1.0, 1.5], d, p=[0.4, 0.6]),
            ))
        s = cat(parts)
        s["sp"] = peony_profile(s["u"]).astype(np.float32)
        self.sepals = permute(s, rng)

    def build_head(self):
        rng = self.rng
        parts = []
        for Ly in LAYERS:
            d = Ly["d"]
            for i in range(Ly["n"]):
                th = 2 * math.pi * i / Ly["n"] + Ly["off"] + rng.normal(0, 0.10)
                aj, lj = rng.normal(0, 0.06), rng.uniform(0.92, 1.08)
                pj, wj = rng.random(), rng.uniform(-0.4, 0.4)
                rj = rng.uniform(0, 2 * math.pi)
                u, v = area_u(rng, d, peony_profile), sample_v(rng, d, 0.16)
                col = palette_pick(rng, Ly["pal"], (1.0 - u) * 0.85 + rng.normal(0, 0.11, d))
                sel = ((np.abs(v) > 0.84) | (u > 0.86)) & (rng.random(d) < 0.55)
                col[sel] = palette_pick(rng, RIM_PAL, rng.random(int(sel.sum())))
                hl = rng.random(d) < 0.045
                col[hl] = palette_pick(rng, HI_PAL, rng.random(int(hl.sum())))
                fl = (rng.random(d) < 0.015) & (u < 0.45)
                col[fl] = palette_pick(rng, GOLD_PAL, rng.random(int(fl.sum())))
                f = lambda val: np.full(d, val, np.float32)
                parts.append(dict(
                    th=f(th), aj=f(aj), pj=f(pj), wj=f(wj), rj=f(rj),
                    u=u.astype(np.float32), v=v.astype(np.float32),
                    ac=f(Ly["ac"]), ao=f(Ly["ao"]), kc=f(Ly["kc"]), ko=f(Ly["ko"]),
                    L=f(Ly["L"] * lj), wc=f(Ly["wc"]), wo=f(Ly["wo"]),
                    rf=f(Ly["rf"]), yoff=f(Ly["yoff"]),
                    live=col, wilt=palette_pick(rng, WILT_PAL, 0.4 * u + 0.6 * rng.random(d), spread=0.7),
                    rn=rng.random(d).astype(np.float32),
                    rad=rng.choice([1.0, 1.5, 2.0], d, p=[0.3, 0.45, 0.25])))
        h = cat(parts)
        h["sp"] = peony_profile(h["u"]).astype(np.float32)
        self.head = permute(h, rng)

    def build_stamens(self):
        rng, n, nf = self.rng, 560, 52
        fid = rng.integers(0, nf, n)
        t = 1 - rng.random(n) ** 1.6
        live = palette_pick(rng, STAMEN_PAL, t, spread=0.35)
        self.st = permute(dict(
            th=rng.uniform(0, 2 * math.pi, nf)[fid].astype(np.float32),
            beta=rng.uniform(0.18, 0.72, nf)[fid].astype(np.float32),
            ell=rng.uniform(0.28, 0.48, nf)[fid].astype(np.float32),
            t=t.astype(np.float32), live=live,
            wilt=palette_pick(rng, STAMEN_WILT, rng.random(n), spread=0.6),
            rad=np.where(t > 0.88, 2.0, rng.choice([1.0, 1.5], n)).astype(np.float32)), rng)

    def build_leaves(self):
        rng, parts = self.rng, []
        d_sub = 250
        sub_defs = [
            (0.00, 1.00, 0.30, 0.30),
            (+0.52, 0.80, 0.24, 0.26),
            (-0.52, 0.80, 0.24, 0.26),
        ]
        for j in range(len(LEAF_DEFS)):
            for ang_off, s_len, s_wid, base_off in sub_defs:
                u = area_u(rng, d_sub, peony_leaflet_profile)
                v = sample_v(rng, d_sub, 0.12)
                v_rib = rng.random(d_sub) < 0.08
                v[v_rib] = rng.normal(0, 0.025, int(v_rib.sum()))
                live = palette_pick(rng, LEAF_PAL, u + rng.normal(0, 0.1, d_sub))
                live[v_rib] = palette_pick(rng, RIB_PAL, rng.random(int(v_rib.sum())))
                f = lambda val: np.full(d_sub, val, np.float32)
                parts.append(dict(
                    lid=np.full(d_sub, j),
                    u=u.astype(np.float32), v=v.astype(np.float32),
                    ang_off=f(ang_off), s_len=f(s_len), s_wid=f(s_wid), base_off=f(base_off),
                    live=live,
                    wilt=palette_pick(rng, LEAF_WILT, rng.random(d_sub), spread=0.8),
                    rn=rng.random(d_sub).astype(np.float32),
                    rad=rng.choice([1.0, 1.5, 2.0], d_sub, p=[0.35, 0.45, 0.2])))
        self.leaf = permute(cat(parts), rng)

    def build_fx(self):
        rng = self.rng
        n = 550
        r = np.minimum(np.abs(rng.normal(0, 0.45, n)), 1.25)
        self.halo = permute(dict(
            a=rng.uniform(0, 2 * math.pi, n), r=r,
            b=((1 - r / 1.25) ** 1.8 * 0.25).astype(np.float32),
            fl=rng.random(n).astype(np.float32)), rng)

        m = 45
        self.spark = dict(
            a=rng.uniform(0, 2 * math.pi, m), rho=rng.random(m), ph=rng.random(m),
            sp=rng.uniform(0.5, 1.1, m), rad=np.ones(m, np.float32),
            hue=rng.random(m))

        m = 260
        xl = self.cx + rng.normal(0, 0.12 * self.H, m)
        self.fall = dict(
            r0=rng.random(m), ox=rng.normal(0, 1, m), oy=rng.normal(0, 1, m),
            xl=xl, yl=self.surface(xl) - rng.random(m) * 0.012 * self.H,
            ph=rng.uniform(0, 6.28, m),
            col=palette_pick(rng, WILT_PAL, rng.random(m), spread=0.8),
            rad=rng.choice([1.5, 2.0], m))

    def render(self, t):
        H, W = self.H, self.W
        stem, size, bloom, wilt, leaf, glow = state(t)
        canvas = self.base.copy()
        B = Batch()
        Lf = self.Lf

        arch = float(smoothstep(0.62, 0.04, stem)) * (1.0 - wilt)

        L = self.Ls * stem
        sway = 0.012 * H * math.sin(t * 0.9) * stem * (1 - 0.6 * wilt) * (1.0 - 0.6 * arch)
        P = self.ctrl(L, wilt, sway, arch)
        hx, hy = P[3]

        # Toprağı yararak sağa ve sola açılan toprak topakları
        C = self.clods
        cp = np.clip((t - C["t0"]) / C["dur"], 0, 1)
        cx_c = C["x0"] + C["dx"] * (1.0 - (1.0 - cp) ** 2.2)
        cy_base = C["y0"] + (C["y_end"] - C["y0"]) * cp
        cy_c = cy_base - C["arc"] * np.sin(np.pi * cp)
        cz_c = np.where(C["front"], -470.0, -520.0)
        B.add(cx_c, cy_c, C["col"], C["rad"], cz_c)

        # Şakayık gövdesi ve taban filiz kınları
        if stem > 0.01:
            S = self.stem
            nv = int(len(S["s"]) * np.clip(stem, 0.06, 1))
            s = S["s"][:nv]
            x, y, dx, dy = bez(P, s)
            nn = np.hypot(dx, dy) + 1e-6
            wst = 0.0095 * H * (1 - 0.22 * s) * (1 - 0.25 * wilt) * np.clip(0.45 + stem * 1.1, 0.45, 1)
            lat = S["lat"][:nv] * wst
            wi = np.clip(wilt * (0.75 + 0.5 * s) * (0.7 + 0.5 * S["rn"][:nv]), 0, 1)
            B.add(x - dy / nn * lat, y + dx / nn * lat,
                  mixcol(S["live"][:nv], S["wilt"][:nv], wi), S["rad"][:nv], np.full(nv, -500.0))

            if stem > 0.04:
                Sh = self.sheaths
                sh_open = float(smoothstep(stem, 0.04, 0.32))
                s_idx = np.clip(Sh["s_pos"] / max(stem, 1e-3), 0, 0.95)
                sx0, sy0, _, _ = bez(P, s_idx)
                ang_sh = Sh["ang"] * (0.35 + 0.85 * sh_open) - 0.35 * wilt
                LL_sh = H * Sh["slen"] * sh_open
                u_sh, v_sh = Sh["u"], Sh["v"]
                lat_sh = v_sh * 0.28 * LL_sh * profile(u_sh)
                X_sh = sx0 + LL_sh * u_sh * Sh["side"] * np.sin(ang_sh) + lat_sh * np.cos(ang_sh)
                Y_sh = sy0 - LL_sh * u_sh * np.cos(ang_sh) + lat_sh * Sh["side"] * np.sin(ang_sh)
                B.add(X_sh, Y_sh, mixcol(Sh["live"], Sh["wilt"], np.full(len(u_sh), wilt, np.float32)),
                      Sh["rad"], np.full(len(u_sh), -485.0))

        # 2 ana dal üzerinde 3 parçalı şakayık yaprakları
        if leaf > 0.02 and stem > 0.05:
            S = self.leaf
            nv = int(len(S["u"]) * np.clip(leaf, 0.15, 1))
            sa = np.array([d[0] for d in LEAF_DEFS])
            ax, ay, _, _ = bez(P, sa)
            lid = S["lid"][:nv]
            m = np.array([d[1] for d in LEAF_DEFS], np.float32)[lid]
            lfac = np.array([d[2] for d in LEAF_DEFS], np.float32)[lid]
            a0 = np.array([d[3] for d in LEAF_DEFS], np.float32)[lid] + (1 - leaf) * 0.8 - 0.6 * wilt
            c = np.array([d[4] for d in LEAF_DEFS], np.float32)[lid] - 0.5 * wilt
            u, v = S["u"][:nv], S["v"][:nv]
            LL_main = 0.17 * H * lfac * leaf * (1 - 0.25 * wilt)

            b_off = S["base_off"][:nv] * LL_main
            bx = ax[lid] + b_off * m * np.cos(a0)
            by = ay[lid] - b_off * np.sin(a0)

            LL = LL_main * S["s_len"][:nv]
            a_leaf = a0 + S["ang_off"][:nv] * (0.55 + 0.45 * leaf)
            am = a_leaf + c * u * 0.5
            al = a_leaf + c * u
            sc = sinc(c * u * 0.5)
            lat = v * S["s_wid"][:nv] * LL * peony_leaflet_profile(u)
            X = bx + LL * u * m * np.cos(am) * sc - lat * np.sin(al)
            Yup = LL * u * np.sin(am) * sc + lat * m * np.cos(al)
            wi = np.clip(wilt * (0.9 + 0.5 * u + 0.3 * S["rn"][:nv]) - 0.1, 0, 1)
            B.add(X, by - Yup, mixcol(S["live"][:nv], S["wilt"][:nv], wi),
                  S["rad"][:nv], np.full(nv, -450.0))

        # Şakayık başı (Çanak yapraklar + Katmerli fırfırlı taç yapraklar + Altın polenler)
        if stem > 0.01 and size > 0.03:
            phi = wilt * 2.75 + arch * 0.21 + 0.032 * math.sin(t * 0.9 + 1.0) * (1 - wilt) * (1 - 0.5 * arch)
            tau = 0.14 + 0.64 * bloom - 0.45 * wilt
            cphi, sphi, ct, st_ = math.cos(phi), math.sin(phi), math.cos(tau), math.sin(tau)
            Ls_ = Lf * size

            def project(xl, yl, zl):
                yp = yl * ct - zl * st_
                zp = yl * st_ + zl * ct
                return hx + xl * cphi + yp * sphi, hy - (-xl * sphi + yp * cphi), zp, yp

            # 1) Taç yaprakların altındaki çanak yapraklar (solarken içe kapanarak çiçeği sarar)
            Sep = self.sepals
            nv_s = int(len(Sep["u"]) * np.clip(size ** 1.4 * 1.3, 0.42, 1.0))
            u_s, v_s = Sep["u"][:nv_s], Sep["v"][:nv_s]
            A0_open = Sep["ac"][:nv_s] + (Sep["ao"][:nv_s] - Sep["ac"][:nv_s]) * bloom
            K_open = Sep["kc"][:nv_s] + (Sep["ko"][:nv_s] - Sep["kc"][:nv_s]) * bloom
            A0_s = A0_open * (1.0 - wilt) + 0.72 * wilt
            K_s = K_open * (1.0 - wilt) - 0.28 * wilt
            Lp_s = Ls_ * Sep["L"][:nv_s] * (1.0 - 0.08 * wilt)
            am_s = A0_s + K_s * u_s * 0.5
            sc_s = sinc(K_s * u_s * 0.5)
            w_s = (Sep["wc"][:nv_s] + (Sep["wo"][:nv_s] - Sep["wc"][:nv_s]) * bloom) * (1.0 - 0.20 * wilt)
            lat_s = v_s * w_s * Lp_s * Sep["sp"][:nv_s]
            rr_s = Lp_s * u_s * np.sin(am_s) * sc_s + 0.044 * Ls_ - 0.35 * lat_s * lat_s / (Lp_s + 1.0)
            hh_s = Lp_s * u_s * np.cos(am_s) * sc_s - 0.01 * Ls_
            cth_s, sth_s = np.cos(Sep["th"][:nv_s]), np.sin(Sep["th"][:nv_s])
            Xs, Ys, zps, _ = project(cth_s * rr_s - sth_s * lat_s, hh_s, sth_s * rr_s + cth_s * lat_s)
            B.add(Xs, Ys, mixcol(Sep["live"][:nv_s], Sep["wilt"][:nv_s], np.full(nv_s, wilt, np.float32)),
                  Sep["rad"][:nv_s], zps - 4.0)

            # 2) Katmerli ve fırfırlı şakayık taç yaprakları
            vis = float(np.clip(size ** 1.6 * 1.2, 0.35, 1.0))
            h = self.head
            nv = int(len(h["u"]) * vis)
            g = {k: val[:nv] for k, val in h.items()}
            u, v = g["u"], g["v"]
            A0 = g["ac"] + (g["ao"] - g["ac"]) * bloom + g["aj"]
            A0 = A0 * (1 - 0.60 * wilt) + wilt * g["wj"] * 0.25
            K = g["kc"] + (g["ko"] - g["kc"]) * bloom + wilt * (0.6 + 0.6 * g["pj"])
            Lp = Ls_ * g["L"] * (1 - 0.28 * wilt * g["pj"])
            am = A0 + K * u * 0.5
            sc = sinc(K * u * 0.5)

            ruffle = np.sin(v * 8.5 + g["rj"]) * (u ** 1.7) * g["rf"] * (0.35 + 0.65 * bloom)
            rr = Lp * u * np.sin(am) * sc + ruffle * 0.022 * Ls_
            hh = Lp * u * np.cos(am) * sc * (1.0 + 0.08 * (1.0 - v * v) * u) + g["yoff"] * Ls_ + ruffle * 0.042 * Ls_
            lat = v * (g["wc"] + (g["wo"] - g["wc"]) * bloom) * Lp * g["sp"]
            rr = rr + 0.03 * Ls_ - 0.45 * lat * lat / (Lp + 1.0)

            cth, sth = np.cos(g["th"]), np.sin(g["th"])
            X, Y, zp, yp = project(cth * rr - sth * lat, hh, sth * rr + cth * lat)
            shade = np.clip(0.70 + 0.30 * np.clip(zp / Ls_ * 0.5 + 0.5, 0, 1) + 0.14 * (hh / Ls_), 0.48, 1.22)
            wi = np.clip(wilt * (1.0 + 0.7 * u + 0.4 * g["rn"]) - 0.2, 0, 1)
            col = mixcol(g["live"], g["wilt"], wi) * shade[:, None]
            B.add(X, Y, col, g["rad"], zp)

            # 3) Merkezdeki altın polen tacı
            ss = float(smoothstep(bloom, 0.60, 0.98))
            if ss > 0.02:
                S = self.st
                nv2 = int(len(S["t"]) * np.clip(size ** 2, 0.25, 1))
                g = {k: val[:nv2] for k, val in S.items()}
                ell = Ls_ * ss * g["ell"]
                beta = g["beta"] * (0.6 + 0.4 * bloom) + wilt * 0.3
                r = ell * g["t"] * np.sin(beta) + 0.015 * Ls_
                yl = 0.10 * Ls_ + ell * g["t"] * np.cos(beta)
                X, Y, zp, _ = project(np.cos(g["th"]) * r, yl, np.sin(g["th"]) * r)
                w = np.full(nv2, wilt, np.float32)
                B.add(X, Y, mixcol(g["live"], g["wilt"], w), g["rad"], zp + 2.0)

            # 4) Sade arka ışık halesi ve hafif toz zerrecikleri
            if glow > 0.02:
                axis = np.array([math.sin(phi), -math.cos(phi)])
                ccx, ccy = hx + axis[0] * 0.45 * Ls_, hy + axis[1] * 0.45 * Ls_
                Hh = self.halo
                nh = int(len(Hh["a"]) * glow)
                rh = Hh["r"][:nh] * Ls_ * 0.98
                br = Hh["b"][:nh] * glow * (0.85 + 0.25 * np.sin(t * 1.3 + Hh["fl"][:nh] * 6.28))
                B.add(ccx + np.cos(Hh["a"][:nh]) * rh, ccy + np.sin(Hh["a"][:nh]) * rh,
                      np.asarray([175, 58, 105], np.float32)[None, :] * br[:, None],
                      np.ones(nh), np.full(nh, -2000.0))

                Sp = self.spark
                life = (t * 0.08 * Sp["sp"] + Sp["ph"]) % 1.0
                rho = (0.35 + 0.85 * Sp["rho"]) * Ls_ * (0.6 + 0.5 * life)
                px = ccx + np.cos(Sp["a"]) * rho
                py = ccy + np.sin(Sp["a"]) * rho - life * 0.22 * Ls_
                bs = (np.sin(np.pi * life) ** 0.9 * glow * 0.65)[:, None]
                cs = np.where(Sp["hue"][:, None] < 0.5, np.asarray([255, 215, 165], np.float32),
                              np.asarray([255, 145, 185], np.float32))
                B.add(px, py, cs * bs, Sp["rad"], np.full(len(px), 2000.0))

            # 5) Solarken toprağa dökülen kuru şakayık yaprağı parçaları
            if wilt > 0.02:
                F = self.fall
                fp = np.clip((wilt * 1.05 - F["r0"] * 0.7) / 0.35, 0, 1)
                mk = fp > 0
                if mk.any():
                    f = fp[mk]
                    sx = hx + F["ox"][mk] * 0.18 * Ls_
                    sy = hy + F["oy"][mk] * 0.18 * Ls_ + 0.25 * Ls_
                    x = sx + (F["xl"][mk] - sx) * f + np.sin(f * 6.28 + F["ph"][mk]) * 0.03 * H * (1 - f)
                    y = sy + (F["yl"][mk] - sy) * f * f
                    B.add(x, y, F["col"][mk], F["rad"][mk], np.full(int(mk.sum()), 500.0))

        B.draw(canvas)
        return canvas


def save_png():
    H = 1000
    plant = Plant(H, H)
    times = [3.0, 9.0, 16.0, 26.0, 41.0]
    frames = []
    for i, tt in enumerate(times):
        a = plant.render(tt)
        Image.fromarray(a).save(f"flower_{i + 1}.png")
        frames.append(Image.fromarray(a).resize((500, 500), Image.LANCZOS))
    strip = Image.new("RGB", (500 * len(frames), 500))
    for i, f in enumerate(frames):
        strip.paste(f, (500 * i, 0))
    strip.save("flower_stages.png")
    print("Saved: flower_stages.png and stage frames")


def save_gif(fps=12, size=640):
    plant = Plant(size, size)
    frames = [Image.fromarray(plant.render(i / fps)).convert("P", palette=Image.ADAPTIVE)
              for i in range(int(T_END * fps) + 1)]
    frames[0].save("flower.gif", save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0, optimize=False)
    print("Saved: flower.gif")


class App:
    def __init__(self):
        import tkinter as tk
        from PIL import ImageTk

        self.root = tk.Tk()
        self.root.title("Pointillism Peony")
        self.root.configure(bg="black")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        H = int(min(sh * WIN_FRAC, sw * 0.96))
        W = H
        self.root.geometry(f"{W}x{H}+{(sw - W) // 2}+{max(0, (sh - H) // 2 - 20)}")
        self.cv = tk.Canvas(self.root, width=W, height=H, bg="black", highlightthickness=0)
        self.cv.pack(fill="both", expand=True)
        self.cv.create_text(W // 2, H // 2, text="preparing...", fill="#777777")
        self.root.update()

        self.plant = Plant(W, H)
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.plant.render(0)))
        self.cv.delete("all")
        self.cv.create_image(0, 0, anchor="nw", image=self.photo)
        self.root.bind("<Escape>", lambda e: self.root.destroy())
        self.root.bind("<space>", lambda e: self.toggle())
        self.root.bind("<r>", lambda e: self.restart())
        self.root.bind("<s>", lambda e: Image.fromarray(self.plant.render(self.clock / TIME_SCALE)).save("flower_frame.png"))
        self.clock, self.last, self.paused = 0.0, time.perf_counter(), False
        self.tick()

    def toggle(self):
        self.paused = not self.paused

    def restart(self):
        self.clock = 0.0

    def tick(self):
        now = time.perf_counter()
        if not self.paused:
            self.clock += now - self.last
        self.last = now
        t = self.clock / TIME_SCALE
        if LOOP and t > T_END + 4:
            self.clock, t = 0.0, 0.0
        self.photo.paste(Image.fromarray(self.plant.render(t)))
        self.root.after(TICK_MS, self.tick)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    if "--png" in sys.argv:
        save_png()
    elif "--gif" in sys.argv:
        save_gif()
    else:
        App().run()