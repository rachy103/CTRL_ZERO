import itertools, math
from sim_parking_logic_arc import run, BASE
def summary(P, yo=None, yaw0=0.0):
    rows=[]
    for m,c in itertools.product((1,2,3,4),(1,2)):
        r=run(m,c,P,y_override=yo,yaw0_deg=yaw0)
        rows.append(r)
    xe=[r['x_err']*100 for r in rows]; ya=[r['yaw']-270 for r in rows]
    return min(xe),max(xe),min(ya),max(ya),min(r['mingap'] for r in rows)*100,sum(r['hit'] is not None for r in rows),sum(r['inside'] for r in rows)
print("fwd sweep (marker y / center y): xerr min/max cm, yawerr, mingap cm, hits, inside")
for f in (2.3,2.7,2.9,3.0,3.05,3.1,3.15,3.2):
    P=dict(BASE,fwd_m=f)
    print(f, ["%.0f/%.0f %.1f/%.1f gap%.0f hit%d in%d"%summary(P,yo) for yo in (None,-0.608)])
print("sensitivity at fwd=3.1")
B=dict(BASE,fwd_m=3.1)
for name,P,yaw0 in [("nominal",B,0),("yaw0 +3 (nose left at stop)",B,3),("yaw0 -3",B,-3),
                    ("arc_m +10% (real faster)",dict(B,arc_m=3.19),0),("arc_m -10%",dict(B,arc_m=2.61),0),
                    ("max steer 90% (R larger)",dict(B,steer_scale=0.9),0),("fwd +10% (faster)",dict(B,fwd_m=3.41),0),("fwd -10%",dict(B,fwd_m=2.79),0)]:
    print(name, "%.0f/%.0f yaw %.1f/%.1f gap%.0f hit%d in%d"%summary(P,None,yaw0))
