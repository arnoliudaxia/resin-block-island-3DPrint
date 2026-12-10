"""
树脂块微缩岛屿 —— 程序化贴图/高度图生成器 (numpy + Pillow)

所有尺寸使用"设计单位": 树脂块 x,y ∈ [-1,1], z ∈ [0,H]。
输出 (textures/):
  height_mesh.png   513²  16bit  地形高度 (z ∈ [-0.5, 2.5])      -> Blender 地形网格
  ripple.png        513²  16bit  水面起伏 (z ∈ [-0.05, 0.05])   -> Blender 水面网格
  terrain_albedo.png 2048² sRGB  地形分层着色 (高度/坡度)
  water_top.png      2048² RGBA  水面: 浅深水混色 / 泡沫 / 手绘高光
  resin_side.png     2048x768 RGBA 树脂块侧面: 深度渐变 / 边缘高光 / 假反射
  section.png        2048x256 sRGB  海床剖面 (沙层)
"""
import os
import time
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ 常量
H = 1.5            # 块高
ZW = 1.5           # 水位 = 顶面
R_EDGE = 0.14      # 圆角半径
INSET = 0.006      # 地形相对块体表面的内缩
A = 1.0 - R_EDGE   # 平直部分半长
ARC = np.pi * R_EDGE / 2
SEG = 2 * A + ARC  # 每条边 + 一个圆角 的周长
PERIM = 4 * SEG

IC = (0.33, 0.35)  # 岛屿中心
DIRB = (np.sqrt(0.5), np.sqrt(0.5))   # 背向相机的方向 (+x,+y)
AU, AV = 0.70, 0.60   # 岛体轮廓半轴 (沿背向 / 横向)
BAY_O = -0.52         # 海湾圆心 (沿背向坐标)
BAY_R = 0.44          # 海湾半径
BEACH_W = 0.27        # 沙滩宽度
SMK = 0.08            # 海岸线平滑半径

# 岩石: name, x, y, top_z, rx, ry, height, rot(deg)   (与 Blender 端共享)
ROCKS = [
    ("stack",    0.400, -0.620, ZW + 0.150, 0.120, 0.100, 0.360,  20.0),
    ("left",    -0.360,  0.520, ZW + 0.085, 0.085, 0.075, 0.220,  70.0),
    ("bay",     -0.144, -0.124, ZW + 0.050, 0.070, 0.060, 0.220, -30.0),
    ("shelf",   -0.300, -0.050, ZW - 0.035, 0.100, 0.085, 0.200, -50.0),
    ("mid",     -0.420, -0.400, ZW + 0.095, 0.100, 0.085, 0.520,  35.0),
    ("deep1",   -0.620, -0.640, 0.700,      0.160, 0.130, 0.360,  60.0),
    ("deep2",    0.020, -0.830, 1.200,      0.120, 0.105, 0.360,   0.0),
    ("deep3",   -0.860, -0.180, 0.860,      0.110, 0.095, 0.360,  25.0),
]


# ------------------------------------------------------------------ 噪声
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def _hash2(ix, iy, seed):
    h = (ix.astype(np.uint64) * np.uint64(73856093)) ^ (iy.astype(np.uint64) * np.uint64(19349663))
    h ^= np.uint64((seed * 2654435761 + 12345) & 0xFFFFFFFF)
    h &= np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(15))) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(3266489917)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    return h


def _hash3(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(73856093)) ^ (iy.astype(np.uint64) * np.uint64(19349663)) ^ (iz.astype(np.uint64) * np.uint64(83492791))
    h ^= np.uint64((seed * 2654435761 + 12345) & 0xFFFFFFFF)
    h &= np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(15))) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(3266489917)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    return h


_G2X = np.array([1, -1, 1, -1, 1, -1, 0, 0], dtype=np.float32)
_G2Y = np.array([1, 1, -1, -1, 0, 0, 1, -1], dtype=np.float32)
_G3 = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]], dtype=np.float32)


def perlin2(x, y, seed=0):
    x0 = np.floor(x)
    y0 = np.floor(y)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    def g(ix_, iy_, dx, dy):
        h = (_hash2(ix_, iy_, seed) & np.uint64(7)).astype(np.intp)
        return _G2X[h] * dx + _G2Y[h] * dy

    n00 = g(ix, iy, fx, fy)
    n10 = g(ix + 1, iy, fx - 1, fy)
    n01 = g(ix, iy + 1, fx, fy - 1)
    n11 = g(ix + 1, iy + 1, fx - 1, fy - 1)
    return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v) * 0.7071


def perlin3(x, y, z, seed=0):
    x0 = np.floor(x)
    y0 = np.floor(y)
    z0 = np.floor(z)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    iz = z0.astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fz = (z - z0).astype(np.float32)
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    w = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)

    def g(ix_, iy_, iz_, dx, dy, dz):
        h = (_hash3(ix_, iy_, iz_, seed) % np.uint64(12)).astype(np.intp)
        gr = _G3[h]
        return gr[..., 0] * dx + gr[..., 1] * dy + gr[..., 2] * dz

    def tri(a, b, c, t):
        return lerp(lerp(a, b, t), lerp(c, 0.0, 0.0), 0.0) if False else a + (b - a) * t

    n000 = g(ix, iy, iz, fx, fy, fz)
    n100 = g(ix + 1, iy, iz, fx - 1, fy, fz)
    n010 = g(ix, iy + 1, iz, fx, fy - 1, fz)
    n110 = g(ix + 1, iy + 1, iz, fx - 1, fy - 1, fz)
    n001 = g(ix, iy, iz + 1, fx, fy, fz - 1)
    n101 = g(ix + 1, iy, iz + 1, fx - 1, fy, fz - 1)
    n011 = g(ix, iy + 1, iz + 1, fx, fy - 1, fz - 1)
    n111 = g(ix + 1, iy + 1, iz + 1, fx - 1, fy - 1, fz - 1)
    x00 = lerp(n000, n100, u)
    x10 = lerp(n010, n110, u)
    x01 = lerp(n001, n101, u)
    x11 = lerp(n011, n111, u)
    return lerp(lerp(x00, x10, v), lerp(x01, x11, v), w) * 0.6


def fbm2(x, y, octaves=3, seed=0, lac=2.0, gain=0.5):
    amp = 1.0
    tot = 0.0
    norm = 0.0
    f = 1.0
    for o in range(octaves):
        tot = tot + amp * perlin2(x * f + 17.3 * o, y * f - 9.1 * o, seed + o * 101)
        norm += amp
        amp *= gain
        f *= lac
    return tot / norm


def fbm3(x, y, z, octaves=3, seed=0, lac=2.0, gain=0.5):
    amp = 1.0
    tot = 0.0
    norm = 0.0
    f = 1.0
    for o in range(octaves):
        tot = tot + amp * perlin3(x * f + 13.7 * o, y * f - 5.3 * o, z * f + 7.9 * o, seed + o * 101)
        norm += amp
        amp *= gain
        f *= lac
    return tot / norm


def voronoi2(x, y, seed=0, jitter=0.9):
    x0 = np.floor(x)
    y0 = np.floor(y)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    f1 = np.full(x.shape, 1e9, dtype=np.float32)
    f2 = np.full(x.shape, 1e9, dtype=np.float32)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx = ix + ox
            cy = iy + oy
            h1 = _hash2(cx, cy, seed)
            h2 = _hash2(cx, cy, seed + 7919)
            px = cx + 0.5 + jitter * ((h1 & np.uint64(0xFFFF)).astype(np.float32) / 65535.0 - 0.5)
            py = cy + 0.5 + jitter * ((h2 & np.uint64(0xFFFF)).astype(np.float32) / 65535.0 - 0.5)
            d = np.hypot(px - x, py - y).astype(np.float32)
            f2 = np.minimum(f2, np.maximum(f1, d))
            f1 = np.minimum(f1, d)
    return f1, f2


def rsdf(x, y, half=1.0, r=R_EDGE):
    """圆角方形有符号距离 (内部为负)."""
    qx = np.abs(x) - (half - r)
    qy = np.abs(y) - (half - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def col(*c):
    return np.array(c, dtype=np.float32)


def mix3(a, b, t):
    """a,b: (...,3) 或 (3,), t: (...)"""
    t = t[..., None]
    return a * (1.0 - t) + b * t


# ------------------------------------------------------------------ 地形
def terrain(x, y):
    wx = 0.05 * fbm2(x * 2.2 + 11.3, y * 2.2 + 4.1, 3, 1)
    wy = 0.05 * fbm2(x * 2.2 - 7.7, y * 2.2 + 9.2, 3, 2)
    px = x + wx - IC[0]
    py = y + wy - IC[1]
    u = px * DIRB[0] + py * DIRB[1]              # 背向坐标
    v = -px * DIRB[1] + py * DIRB[0]             # 横向坐标
    r = np.hypot(px, py)
    cphi = u / np.maximum(r, 1e-6)
    sphi = v / np.maximum(r, 1e-6)
    r_out = AU * AV / np.sqrt((AV * cphi) ** 2 + (AU * sphi) ** 2) + 0.035 * fbm2(x * 4.5 + 3.1, y * 4.5 + 8.2, 3, 3)
    ob = np.hypot(u - BAY_O, v)                  # 到海湾圆心的距离
    r_bay = BAY_R + 0.02 * fbm2(x * 5.0 + 0.7, y * 5.0 + 2.3, 2, 9)
    s_out = r - r_out
    s_bay = r_bay - ob
    s = 0.5 * (s_out + s_bay + np.sqrt((s_out - s_bay) ** 2 + SMK * SMK))   # 海岸线带符号距离, >0 为海
    wsh = smoothstep(0.15, -0.30, u)             # 0=岛背/两侧(陡) 1=海湾及前海(缓)
    seabed = 0.30 + 0.05 * fbm2(x * 1.4 + 1.7, y * 1.4 + 2.9, 3, 4) + 0.015 * (x + y)
    # 海侧: 浅水陆棚 + 陡降
    a = lerp(1.6, 0.30, wsh)
    s1 = lerp(0.05, 0.28, wsh)
    dw = lerp(0.32, 0.50, wsh)
    shelf = a * np.minimum(np.maximum(s, 0.0), s1)
    drop = smoothstep(s1, s1 + dw, s)
    depth_open = shelf + (ZW - seabed - shelf) * drop
    # 海湾内: 浅碗状, 不出现"深坑"
    depth_bay = 0.22 * (1.0 - np.exp(-(np.maximum(s, 0.0) / 0.28) ** 1.3))
    mb = smoothstep(0.75, 0.35, s) * wsh
    depth = lerp(depth_open, depth_bay, mb)
    z_sea = ZW - depth
    # 陆侧: 沙滩 + 悬崖 + 平台
    d_bay = -s_bay
    d_out = -s_out
    t = np.clip(d_bay / BEACH_W, 0.0, 1.0)
    beach = 0.075 * (0.45 * t + 0.55 * t * t) * smoothstep(0.0, 0.08, d_out)
    cw = 0.11 + 0.025 * fbm2(x * 4.0 + 5.5, y * 4.0 + 1.2, 2, 5)
    cn = 0.035 * fbm2(x * 6.5, y * 6.5, 3, 7)
    tc_bay = np.clip((d_bay - BEACH_W + cn) / cw, 0.0, 1.0)
    tc_out = np.clip((d_out + cn) / cw, 0.0, 1.0)
    tc = np.minimum(tc_bay, tc_out)
    tcs = tc * tc * (3.0 - 2.0 * tc)
    nstep = 3.0
    q = tcs * nstep
    qf = np.floor(q)
    qt = q - qf
    terr = (qf + smoothstep(0.30, 0.70, qt)) / nstep
    tct = 0.5 * tcs + 0.5 * terr
    plateau = (0.42 + 0.06 * fbm2(x * 3.1 + 0.4, y * 3.1 + 6.6, 3, 6)
               + 0.10 * np.exp(-((x - 0.577) ** 2 + (y - 0.739) ** 2) / 0.012))
    crag = 0.03 * fbm2(x * 11.0, y * 11.0, 2, 8) * 4.0 * tc * (1.0 - tc)
    z_land = ZW + beach + plateau * tct + crag
    z = np.where(s > 0.0, z_sea, z_land).astype(np.float32)
    return z, dict(s=s, b=wsh, t=t, tc=tc, seabed=seabed)


def ripple(x, y, depth, dist):
    shore = (0.0045 * np.sin(dist * 2 * np.pi * 7.0 + 1.5 * fbm2(x * 2.0, y * 2.0, 2, 60))
             * np.exp(-dist / 0.30) * (depth > 0))
    openw = (0.0055 * fbm2(x * 3.5, y * 3.5, 3, 61)
             + 0.0028 * np.sin((x * 0.8 + y * 0.6) * 2 * np.pi * 4.0 + 2.0 * fbm2(x * 2.0, y * 2.0, 2, 62)))
    return (shore + openw).astype(np.float32)


def perim_xy(p, a=A, r=R_EDGE):
    """周长参数 -> 块体侧壁上的 (x, y).  p=0 在 (+a,+a) 圆角中点, 逆时针."""
    p = np.mod(p, 4 * (2 * a + np.pi * r / 2))
    seg = 2 * a + np.pi * r / 2
    arc = np.pi * r / 2
    k = np.floor(p / seg).astype(np.int64)
    q = p - k * seg - arc / 2
    x = np.zeros_like(p, dtype=np.float64)
    y = np.zeros_like(p, dtype=np.float64)
    for kk in range(4):
        m = k == kk
        flat = m & (q <= 2 * a)
        corner = m & (q > 2 * a)
        ang = (q - 2 * a) / r + kk * np.pi / 2
        cx = np.where(kk == 0, a, np.where(kk == 1, -a, np.where(kk == 2, -a, a)))
        cy = np.where(kk == 0, a, np.where(kk == 1, a, np.where(kk == 2, -a, -a)))
        x = np.where(corner, cx + r * np.cos(ang), x)
        y = np.where(corner, cy + r * np.sin(ang), y)
        if kk == 0:
            x = np.where(flat, a - q, x); y = np.where(flat, a, y)
        elif kk == 1:
            x = np.where(flat, -a, x); y = np.where(flat, a - q, y)
        elif kk == 2:
            x = np.where(flat, -a + q, x); y = np.where(flat, -a, y)
        else:
            x = np.where(flat, a, x); y = np.where(flat, -a + q, y)
    return x, y


# ------------------------------------------------------------------ 保存
def save_rgb(name, arr):
    arr = np.clip(arr, 0.0, 1.0)
    im = Image.fromarray((np.flipud(arr) * 255.0 + 0.5).astype(np.uint8), "RGB")
    im.save(os.path.join(OUT, name))


def save_rgba(name, arr):
    arr = np.clip(arr, 0.0, 1.0)
    im = Image.fromarray((np.flipud(arr) * 255.0 + 0.5).astype(np.uint8), "RGBA")
    im.save(os.path.join(OUT, name))


def save_u16(name, arr, lo, hi):
    u = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    im = Image.fromarray(np.flipud((u * 65535.0 + 0.5).astype(np.uint16)))
    im.save(os.path.join(OUT, name))


HZ_LO, HZ_HI = -0.5, 2.5
RP_LO, RP_HI = -0.05, 0.05

# ------------------------------------------------------------------ 主流程
t0 = time.time()
N = 2048
ax = -1.0 + (np.arange(N) + 0.5) * (2.0 / N)
X, Y = np.meshgrid(ax, ax)          # [iy, ix], iy=0 -> y=-1
print("terrain @%d ..." % N, round(time.time() - t0, 1))
Z, T = terrain(X, Y)
cell = 2.0 / N
gy, gx = np.gradient(Z, cell)
GRAD = np.hypot(gx, gy)
DEPTH = np.maximum(ZW - Z, 0.0)
DIST = DEPTH / np.maximum(GRAD, 0.08)

# ---- 地形分层着色 --------------------------------------------------
print("terrain albedo ...", round(time.time() - t0, 1))
n1 = fbm2(X * 6.0, Y * 6.0, 4, 20)
n2 = fbm2(X * 26.0, Y * 26.0, 3, 21)
SAND = col(0.96, 0.875, 0.665)
sand = SAND * (1.0 + 0.055 * n1 + 0.035 * n2)[..., None]
# 浅水沙纹
rip = np.sin((X * 0.83 + Y * 0.56) * 60.0 + 5.0 * fbm2(X * 2.5, Y * 2.5, 2, 22))
sand = sand * (1.0 - 0.045 * smoothstep(0.35, 0.9, rip) * smoothstep(0.0, 0.05, DEPTH) * smoothstep(0.7, 0.3, DEPTH))[..., None]
# 湿沙
wet = smoothstep(0.030, 0.0, Z - ZW) * (Z > ZW - 0.01)
sand = sand * (1.0 - 0.17 * wet)[..., None]
# 草地
g1 = fbm2(X * 5.0, Y * 5.0, 4, 23)
g2 = fbm2(X * 20.0, Y * 20.0, 2, 24)
grass = mix3(col(0.40, 0.71, 0.29), col(0.60, 0.83, 0.34), smoothstep(-0.30, 0.30, g1))
grass = mix3(grass, col(0.78, 0.89, 0.44), 0.55 * smoothstep(0.20, 0.60, g1))
grass = grass * (1.0 + 0.07 * g2)[..., None]
# 岩层
zz = Z + 0.035 * fbm3(X * 3.0, Y * 3.0, Z * 3.0, 3, 25)
band = zz / 0.062
bi = np.floor(band)
bf = band - bi
RCOLS = np.array([[0.82, 0.72, 0.57], [0.70, 0.60, 0.48], [0.88, 0.80, 0.64],
                  [0.63, 0.54, 0.44], [0.78, 0.67, 0.53]], dtype=np.float32)
rock = RCOLS[(bi.astype(np.int64)) % 5]
line = smoothstep(0.0, 0.14, bf) * smoothstep(1.0, 0.86, bf)
rock = rock * (0.80 + 0.20 * line)[..., None]
st = fbm3(X * 15.0, Y * 15.0, Z * 2.2, 3, 26)
rock = rock * (1.0 + 0.11 * st)[..., None]
# 权重
rockw = smoothstep(0.55, 1.0, GRAD)
grassw = smoothstep(ZW + 0.055, ZW + 0.095, Z) * (1.0 - rockw)
alb = sand * (1.0 - grassw - rockw)[..., None] + grass * grassw[..., None] + rock * rockw[..., None]
# 崖顶草檐: 草与岩交界处一条深绿
lip = smoothstep(0.35, 0.6, GRAD) * smoothstep(1.0, 0.75, GRAD) * smoothstep(ZW + 0.1, ZW + 0.2, Z)
alb = mix3(alb, col(0.30, 0.58, 0.26), 0.45 * lip)
# 水下: 深度染色 + 焦散
uw = smoothstep(0.0, 0.015, DEPTH)
tt = 1.0 - np.exp(-DEPTH / 0.55)
filt = mix3(col(1.0, 1.0, 1.0), col(0.38, 0.88, 0.96), 1.0 - np.exp(-DEPTH / 0.14))
alb_uw = mix3(alb, sand, 0.65 * rockw)          # 水下陡坡不显岩层
alb_uw = alb_uw * filt
alb_uw = mix3(alb_uw, col(0.10, 0.56, 0.64), 0.30 * tt)
wx = X + 0.07 * fbm2(X * 2.2, Y * 2.2, 3, 30)
wy = Y + 0.07 * fbm2(X * 2.2 + 9.0, Y * 2.2 + 4.0, 3, 30)
f1a, f2a = voronoi2(wx * 8.0, wy * 8.0, 31)
f1b, f2b = voronoi2(wx * 15.0 + 5.0, wy * 15.0 + 3.0, 32)
ca = (1.0 - smoothstep(0.0, 0.075, f2a - f1a)) * 0.65 + (1.0 - smoothstep(0.0, 0.085, f2b - f1b)) * 0.35
patch = 0.35 + 0.65 * smoothstep(-0.25, 0.25, fbm2(X * 1.6, Y * 1.6, 2, 33))
ca = ca ** 1.6 * patch * smoothstep(0.03, 0.14, DEPTH) * (1.0 - 0.65 * smoothstep(0.5, 1.3, DEPTH)) * (1.0 - 0.8 * rockw)
alb_uw = alb_uw + ca[..., None] * col(0.17, 0.18, 0.12)
alb = mix3(alb, alb_uw, uw)
save_rgb("terrain_albedo.png", alb)

# ---- 水面 (顶面) ---------------------------------------------------
print("water top ...", round(time.time() - t0, 1))
tw = 1.0 - np.exp(-DEPTH / 0.5)
wcol = mix3(col(0.52, 0.96, 0.90), col(0.17, 0.83, 0.80), smoothstep(0.0, 0.45, tw))
wcol = mix3(wcol, col(0.03, 0.53, 0.66), smoothstep(0.40, 1.0, tw))
wcol = wcol * (1.0 + 0.035 * fbm2(X * 2.0, Y * 2.0, 3, 44))[..., None]
walpha = 0.30 + 0.40 * tw
shallow = smoothstep(0.42, 0.22, DEPTH)
# 泡沫
fn1 = fbm2(X * 14.0, Y * 14.0, 3, 40)
fn2 = fbm2(X * 30.0, Y * 30.0, 2, 41)
edge = smoothstep(0.060, 0.034, DIST + 0.022 * fn1)
ff1, ff2 = voronoi2((X + 0.02 * fn1) * 26.0, (Y + 0.02 * fn1) * 26.0, 42)
lace = (smoothstep(0.17, 0.05, ff2 - ff1) * smoothstep(0.14, 0.05, DIST) * smoothstep(0.02, 0.05, DIST)
        * smoothstep(-0.15, 0.20, fbm2(X * 7.0, Y * 7.0, 2, 45)))
l1 = np.exp(-((DIST + 0.03 * fn1 - 0.25) / 0.013) ** 2) * smoothstep(-0.12, 0.22, fn2)
l2 = np.exp(-((DIST + 0.04 * fn1 - 0.41) / 0.011) ** 2) * smoothstep(-0.02, 0.32, fbm2(X * 9.0, Y * 9.0, 2, 43)) * 0.7
foam = np.clip(np.maximum.reduce([edge, lace * 0.9, l1 * 0.85, l2]), 0.0, 1.0) * shallow
# 岩石周围的泡沫环
for (nm, rx0, ry0, topz, rx, ry, hh, rot) in ROCKS:
    cz = topz - hh / 2
    rz = hh / 2
    q = (ZW - cz) / rz
    if abs(q) >= 1.0:
        continue
    k = np.sqrt(1.0 - q * q)
    c, s_ = np.cos(np.deg2rad(rot)), np.sin(np.deg2rad(rot))
    ux = (X - rx0) * c + (Y - ry0) * s_
    uy = -(X - rx0) * s_ + (Y - ry0) * c
    dd = np.hypot(ux / (rx * k), uy / (ry * k))
    ring = (smoothstep(1.26, 1.06, dd + 0.20 * fn1) * smoothstep(0.70, 0.92, dd)
            * (0.30 + 0.70 * smoothstep(-0.10, 0.20, fbm2(X * 5.0, Y * 5.0, 2, 46))))
    foam = np.maximum(foam, ring)
# 假反射: 柔光箱高光带 + 闪点
c0x, c0y = -0.40, -0.36
ang = np.deg2rad(18.0)
al = (X - c0x) * np.cos(ang) + (Y - c0y) * np.sin(ang)
ac = -(X - c0x) * np.sin(ang) + (Y - c0y) * np.cos(ang)
warp = 0.014 * fbm2(X * 9.0, Y * 9.0, 2, 50)
band1 = np.exp(-((al / 0.44) ** 2 + ((ac + 0.03 + warp) / 0.19) ** 2) ** 1.6) * 0.55
band2 = smoothstep(0.030, 0.014, np.abs(ac - 0.215 + warp)) * smoothstep(0.36, 0.24, np.abs(al))
hl = np.maximum(band1, 0.9 * band2 * 0.62)
spark = smoothstep(0.40, 0.52, fbm2(X * 70.0, Y * 70.0, 2, 51)) * smoothstep(0.05, 0.3, DEPTH) * 0.75
# 风格化浪线 (开阔水面上的细白弧线)
wn = fbm2(X * 1.3 + 3.0, Y * 5.5 + 1.0, 3, 52)
wm = fbm2(X * 3.0 + 7.0, Y * 3.0 + 2.0, 2, 53)
wave = ((1.0 - smoothstep(0.0, 0.010, np.abs(wn - 0.30))) * smoothstep(0.05, 0.25, wm)
        * smoothstep(0.12, 0.30, DEPTH) * 0.55)
# 圆角边缘高光
e = -rsdf(X, Y)
rim = smoothstep(0.15, 0.05, e)
outn = np.stack([np.sign(X) * (np.abs(X) > A), np.sign(Y) * (np.abs(Y) > A)], -1)
lit = 0.5 + 0.5 * np.clip(0.6 * outn[..., 0] + 0.8 * outn[..., 1], -1, 1)
rimw = rim * (0.45 + 0.55 * lit)
wcol = mix3(wcol, col(1.0, 1.0, 1.0), hl)
walpha = lerp(walpha, 0.78, hl)
wcol = mix3(wcol, col(1.0, 1.0, 1.0), spark)
walpha = lerp(walpha, 0.9, spark)
wcol = mix3(wcol, col(1.0, 1.0, 1.0), wave)
walpha = lerp(walpha, 0.85, wave)
wcol = mix3(wcol, col(0.985, 1.0, 1.0), foam)
walpha = lerp(walpha, 0.96, foam)
wcol = mix3(wcol, col(0.90, 0.99, 0.97), 0.88 * rimw)
walpha = lerp(walpha, 0.86, rimw)
top = np.concatenate([wcol, walpha[..., None]], -1)
save_rgba("water_top.png", top)

# ---- 网格用高度图 / 水面起伏 ---------------------------------------
print("mesh heightmaps ...", round(time.time() - t0, 1))
M = 513
mx = -1.0 + np.arange(M) * (2.0 / (M - 1))
MX, MY = np.meshgrid(mx, mx)
ZM, _ = terrain(MX, MY)
save_u16("height_mesh.png", ZM, HZ_LO, HZ_HI)
gy2, gx2 = np.gradient(ZM, 2.0 / (M - 1))
DM = np.maximum(ZW - ZM, 0.0)
RM = ripple(MX, MY, DM, DM / np.maximum(np.hypot(gx2, gy2), 0.08))
save_u16("ripple.png", RM, RP_LO, RP_HI)
for (nm, rx0, ry0, topz, rx, ry, hh, rot) in ROCKS:
    zt, _ = terrain(np.array([[rx0]]), np.array([[ry0]]))
    print("  rock %-7s terrain z=%.3f  bottom=%.3f  top=%.3f  depth=%.3f" % (nm, zt[0, 0], topz - hh, topz, ZW - zt[0, 0]))

# ---- 树脂块侧面 ---------------------------------------------------
print("resin side ...", round(time.time() - t0, 1))
PW, PH = 2048, 768
pp = (np.arange(PW) + 0.5) / PW * PERIM
zz_ = (np.arange(PH) + 0.5) / PH * H
PP, ZZ = np.meshgrid(pp, zz_)
tz = ZZ / H
g = smoothstep(0.12, 1.0, tz)
scol = mix3(col(0.06, 0.57, 0.66), col(0.55, 0.94, 0.88), g)
salpha = lerp(0.60, 0.36, g)
# 沙层区域: 降低遮挡, 让海床剖面透出来
_bx, _by = perim_xy(pp)
_hb, _ = terrain(_bx * (1.0 - INSET), _by * (1.0 - INSET))
sandm = smoothstep(-0.02, 0.05, _hb[None, :] - ZZ)
scol = mix3(scol, col(0.80, 0.97, 0.94), 0.75 * sandm)
salpha = lerp(salpha, 0.15, sandm)
# 顶边圆角
zr = (ZZ - (H - R_EDGE)) / R_EDGE
rim_s = smoothstep(0.0, 0.55, zr)
# 底边圆角
zb = (R_EDGE - ZZ) / R_EDGE
scol = mix3(scol, col(0.30, 0.80, 0.80), 0.35 * smoothstep(0.2, 1.0, zb))
salpha = lerp(salpha, 0.50, smoothstep(0.2, 1.0, zb))
# 竖直圆角高光
corner_w = np.zeros_like(PP)
for k, inten in ((1, 0.60), (2, 0.80), (3, 0.50)):
    dp = (PP - k * SEG + PERIM / 2) % PERIM - PERIM / 2
    corner_w = np.maximum(corner_w, inten * np.exp(-(dp / 0.040) ** 2))
corner_w = corner_w * (0.40 + 0.60 * g)
# 窗格假反射
win = np.zeros_like(PP)
for k, (s0, z0) in ((1, (0.80, 0.95)), (2, (0.55, 0.95)), (3, (0.90, 0.95))):
    q = PP - (k * SEG + ARC / 2)
    inside = (q >= 0) & (q <= 2 * A)
    sc = s0 + 0.5 * (ZZ - z0)
    lenm = smoothstep(0.46, 0.34, np.abs(ZZ - z0))
    w1 = smoothstep(0.105, 0.070, np.abs(q - sc)) * lenm * 0.20
    w2 = smoothstep(0.036, 0.018, np.abs(q - sc - 0.36)) * lenm * 0.15
    win = np.maximum(win, np.where(inside, np.maximum(w1, w2), 0.0))
scol = mix3(scol, col(1.0, 1.0, 1.0), win)
salpha = lerp(salpha, 0.80, win)
scol = mix3(scol, col(0.96, 1.0, 0.99), corner_w)
salpha = lerp(salpha, 0.90, corner_w)
scol = mix3(scol, col(0.90, 0.99, 0.97), 0.88 * rim_s)
salpha = lerp(salpha, 0.86, rim_s)
side = np.concatenate([scol, salpha[..., None]], -1)
save_rgba("resin_side.png", side)

# ---- 海床剖面 -----------------------------------------------------
print("section ...", round(time.time() - t0, 1))
SW, SH = 2048, 512
SEC_H = 1.5
sp = (np.arange(SW) + 0.5) / SW * PERIM
sz = (np.arange(SH) + 0.5) / SH * SEC_H
SP, SZ = np.meshgrid(sp, sz)
bx, by = perim_xy(sp)
# 内缩到地形边界
inward = 1.0 - INSET
bx = bx * inward
by = by * inward
hb, _ = terrain(bx, by)
hb = hb[None, :]
nsec = fbm2(SP * 4.0, SZ * 14.0, 3, 70)
nsec2 = fbm2(SP * 40.0, SZ * 40.0, 2, 71)
zs = SZ + 0.018 * fbm2(SP * 3.0, SZ * 3.0, 2, 72)
sec = col(0.90, 0.80, 0.60) * (1.0 + 0.06 * nsec + 0.04 * nsec2)[..., None]
sec = mix3(sec, col(0.80, 0.69, 0.50), smoothstep(0.16, 0.20, zs))
sec = mix3(sec, col(0.70, 0.59, 0.42), smoothstep(0.30, 0.36, zs))
ln = np.exp(-((zs - 0.18) / 0.008) ** 2) + 0.7 * np.exp(-((zs - 0.33) / 0.009) ** 2)
sec = sec * (1.0 - 0.22 * np.clip(ln, 0, 1))[..., None]
pf1, pf2 = voronoi2(SP * 60.0, SZ * 60.0, 73)
peb = smoothstep(0.20, 0.12, pf1) * smoothstep(0.24, 0.30, zs) * (fbm2(SP * 25.0, SZ * 25.0, 2, 74) > 0.18)
sec = mix3(sec, col(0.55, 0.50, 0.44), 0.6 * peb)
topl = smoothstep(0.035, 0.0, hb - SZ)
sec = mix3(sec, col(0.95, 0.87, 0.66) * (1.0 + 0.04 * nsec2)[..., None], topl)
save_rgb("section.png", sec)

# ---- 预览 ---------------------------------------------------------
print("previews ...", round(time.time() - t0, 1))
prev = alb * (1.0 - top[..., 3:4]) + top[..., :3] * top[..., 3:4]
save_rgb("_preview_top.png", prev[::2, ::2])
shade = np.clip(0.55 + 0.45 * (-gx * 0.6 - gy * 0.6 + 0.5) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
save_rgb("_preview_height.png", np.repeat((Z * shade)[::2, ::2, None], 3, -1) / 2.5)
Image.fromarray((np.flipud(side) * 255).astype(np.uint8), "RGBA").resize((1024, 384)).save(os.path.join(OUT, "_preview_side.png"))
print("done", round(time.time() - t0, 1), "s")
