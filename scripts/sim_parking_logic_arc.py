"""Kinematic replay of the local parking_logic sequence (ARC_BACK version)."""
import math, sys, itertools
WB, MAXDEG = 0.603, 18.08
FRONT, REAR, HALFW = 0.801, 0.189, 0.275
LIDAR_BACK = 0.149                       # lidar behind rear axle
DIV = (-0.8727, 0.0685, 1.0095, 1.9541, 2.8975)
TOP, MOUTH = 1.5317, 0.2205
CY = (TOP + MOUTH) / 2
OL, OW = 0.99, 0.55
MARKERS = {1: (4.121, -0.749), 2: (4.121, -0.461), 3: (4.433, -0.749), 4: (4.433, -0.461)}
OBS = {1: (2, 4), 2: (1, 3)}; TARGET = {1: 3, 2: 2}
def bayx(b): return (DIV[b-1] + DIV[b]) / 2
def rect(cx, cy, yaw, lf, lr, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(lf, hw), (lf, -hw), (-lr, -hw), (-lr, hw)]
    return [(cx + c*a - s*b, cy + s*a + c*b) for a, b in pts]
def obs_rect(b):  # nose north, centred in bay
    return rect(bayx(b), CY, math.pi/2, OL/2, OL/2, OW/2)
def sat(p, q):
    for poly in (p, q):
        for i in range(4):
            x1, y1 = poly[i]; x2, y2 = poly[(i+1) % 4]
            nx, ny = y1-y2, x2-x1
            a = [nx*x+ny*y for x, y in p]; b = [nx*x+ny*y for x, y in q]
            if max(a) < min(b) or max(b) < min(a): return False
    return True
def gap(p, q, n=40):
    # min distance between polygons (sampled edges)
    def edge_pts(poly):
        for i in range(4):
            x1, y1 = poly[i]; x2, y2 = poly[(i+1) % 4]
            for k in range(n+1):
                t = k/n; yield x1+(x2-x1)*t, y1+(y2-y1)*t
    if sat(p, q): return 0.0
    P = list(edge_pts(p)); Q = list(edge_pts(q))
    return min(math.hypot(a-c, b-d) for a, b in P for c, d in Q)
def ray_hit(ox, oy, ang, polys, rmax=12.0):
    best = None; dx, dy = math.cos(ang), math.sin(ang)
    for poly in polys:
        for i in range(4):
            x1, y1 = poly[i]; x2, y2 = poly[(i+1) % 4]
            ex, ey = x2-x1, y2-y1
            den = dx*ey - dy*ex
            if abs(den) < 1e-12: continue
            t = ((x1-ox)*ey - (y1-oy)*ex) / den
            u = ((x1-ox)*dy - (y1-oy)*dx) / den
            if t > 0 and 0 <= u <= 1 and (best is None or t < best): best = t
    return best
def run(marker, case, P, y_override=None, yaw0_deg=0.0, verbose=False):
    mx, my = MARKERS[marker]
    x, y, yaw = mx + WB, (my - 0.235) if y_override is None else y_override, math.pi + math.radians(yaw0_deg)
    obs = [obs_rect(b) for b in OBS[case]]
    dt = 0.01; log = []; mingap = 9.0; hit = None
    def step(steer, ds):
        nonlocal x, y, yaw
        d = math.radians(MAXDEG*P['steer_scale']*steer/100)
        yaw += ds / WB * math.tan(d) * (-1 if False else 1) * -1 if False else 0
        # bicycle: yaw rate = v/WB*tan(delta); steer + = right = clockwise (yaw decreases)
        yaw -= ds / WB * math.tan(d)
        x += ds*math.cos(yaw); y += ds*math.sin(yaw)
    def check(tag):
        nonlocal mingap, hit
        car = rect(x, y, yaw, FRONT, REAR, HALFW)
        for i, o in enumerate(obs):
            g = gap(car, o, 8)
            if g < mingap: mingap = g
            if g == 0 and hit is None: hit = (tag, OBS[case][i])
    def mark(name):
        log.append((name, x, y, (math.degrees(yaw)) % 360))
    # SEARCH: until lidar right sector (ROS -90..-85) sees <=2.5 m, after ignore
    lateral = None; travelled = 0.0
    while True:
        step(P['search_steer'], -0.0 + 0.005*1); travelled += 0.005
        lx, ly = x - LIDAR_BACK*math.cos(yaw), y - LIDAR_BACK*math.sin(yaw)
        if travelled > P['ignore_m']:
            r = min([h for a in range(270, 276) for h in [ray_hit(lx, ly, yaw + math.radians(a-360), obs)] if h] or [99])
            if r <= 2.5:
                lateral = r; break
        if x < -3: return None
    mark('SEARCH')
    d = 0.0
    while d < P['fwd_m']:
        step(P['search_steer'], 0.005); d += 0.005
        lx, ly = x - LIDAR_BACK*math.cos(yaw), y - LIDAR_BACK*math.sin(yaw)
        r = min([h for a in range(270, 276) for h in [ray_hit(lx, ly, yaw + math.radians(a-360), obs)] if h] or [99])
        if r <= 2.5: lateral = min(lateral, r)
    mark('FORWARD_AFTER_DETECT')
    mark('STOP_PAUSE')
    d = 0.0
    while d < P['arc_m']:
        step(P['arc_steer'], -0.005); d += 0.005; check('ARC_BACK')
    mark('ARC_BACK')
    R = WB/math.tan(math.radians(MAXDEG)); th = 2.90/R
    shift = R*(1-math.cos(th))
    sb = 0.82 - (shift - lateral) if 0.8 <= lateral <= 1.8 else 0.20
    sb = max(0.0, min(sb, 0.6))
    d = 0.0
    while d < sb:
        step(0, -0.005); d += 0.005; check('STRAIGHT_BACK')
    mark('STRAIGHT_BACK')
    tx = bayx(TARGET[case])
    car = rect(x, y, yaw, FRONT, REAR, HALFW)
    inside = all(DIV[TARGET[case]-1] <= px <= DIV[TARGET[case]] and MOUTH-0.05 <= py <= TOP for px, py in car)
    return dict(log=log, lateral=lateral, sb=sb, x_err=x - tx, yaw=(math.degrees(yaw)) % 360,
                mingap=mingap, hit=hit, inside=inside, rear_y=max(p[1] for p in car))
BASE = dict(steer_scale=1.0, search_steer=0, ignore_m=0.0, fwd_m=2.3, arc_m=2.90, arc_steer=100)
if __name__ == '__main__':
    import json
    mode = sys.argv[1] if len(sys.argv) > 1 else 'marker'
    for m, c in itertools.product((1, 2, 3, 4), (1, 2)):
        yo = -0.608 if mode == 'center' else None
        r = run(m, c, BASE, y_override=yo)
        s = ' '.join(f"{n}:({px:.2f},{py:.2f},{h:.1f})" for n, px, py, h in r['log'])
        print(f"m{m} c{c} lat={r['lateral']:.2f} sb={r['sb']:.2f} xerr={r['x_err']*100:+.0f}cm yaw={r['yaw']:.1f} gap={r['mingap']*100:.0f}cm hit={r['hit']} inside={r['inside']}\n    {s}")
