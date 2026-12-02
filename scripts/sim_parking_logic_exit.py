import math
from sim_parking_logic_arc import rect, obs_rect, gap, WB, MAXDEG, FRONT, REAR, HALFW, OBS, TARGET, bayx, run, BASE
SOUTH, LINE_W = -1.436, 0.05
LINE_IN = SOUTH + LINE_W/2           # aisle-side edge of the left (south) lane line
R = WB/math.tan(math.radians(MAXDEG))
def exit_run(case, approach_m, arc_m, straight_m=1.5, start=None):
    x, y, yaw = start if start else (bayx(TARGET[case]), 1.201, math.radians(270))
    obs = [obs_rect(b) for b in OBS[case]]
    mingap_car = 9; minline = 9
    def body(): return rect(x, y, yaw, FRONT, REAR, HALFW)
    def step(steer, ds):
        nonlocal x, y, yaw
        yaw -= ds/WB*math.tan(math.radians(MAXDEG*steer/100))
        x += ds*math.cos(yaw); y += ds*math.sin(yaw)
    def chk():
        nonlocal mingap_car, minline
        b = body()
        for o in obs: mingap_car = min(mingap_car, gap(b, o, 6))
        minline = min(minline, min(p[1] for p in b) - LINE_IN)
    for _ in range(int(approach_m/0.005)): step(0, 0.005); chk()
    for _ in range(int(arc_m/0.005)): step(100, 0.005); chk()
    arc_end = (x, y, math.degrees(yaw) % 360, min(p[1] for p in body()) - LINE_IN)
    for _ in range(int(straight_m/0.005)): step(0, 0.005); chk()
    end = (x, y, math.degrees(yaw) % 360, min(p[1] for p in body()) - LINE_IN)
    return arc_end, end, mingap_car, minline
print(f"R={R:.3f}  90deg arc = {R*math.pi/2:.3f} m")
print("approach_m | arc-end heading, axle y, left-edge-to-line gap | after 1.5m straight gap | min gap to cars | min gap to line (whole exit)")
for c in (1, 2):
    for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        ae, e, gc, gl = exit_run(c, a, 2.90)
        print(f"c{c} {a:.1f} | {ae[2]:6.1f} y={ae[1]:+.3f} gap={ae[3]*100:5.1f}cm | {e[3]*100:5.1f}cm | car {gc*100:4.1f}cm | line {gl*100:5.1f}cm")
print("arc length sweep (approach 0.3)")
for L in (2.6, 2.7, 2.8, 2.9, 3.0, 3.1):
    ae, e, gc, gl = exit_run(1, 0.3, L)
    print(f"L={L:.2f} | heading {ae[2]:6.1f} gap@arc {ae[3]*100:5.1f}cm gap after 1.5m {e[3]*100:5.1f}cm minline {gl*100:5.1f}cm")
