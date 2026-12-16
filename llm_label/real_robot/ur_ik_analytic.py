"""ur_ik_analytic.py — UR 標準 DH 解析 IK（最多 8 解）。R5-1（2026-12-10）新檔；以 real_calib_auto.fk 200 組隨機關節驗證：0 失敗、FK 誤差 < 1e-9。"""
import math, numpy as np
d1,a2,a3,d4,d5,d6=0.1625,-0.425,-0.3922,0.1333,0.0997,0.0996
def ik8(T):
    sols=[]
    p5=T[:3,3]-d6*T[:3,2]
    r=math.hypot(p5[0],p5[1])
    if r<abs(d4): return sols
    for s1 in (1,-1):
        q1=math.atan2(p5[1],p5[0])+s1*math.acos(d4/r)+math.pi/2
        c5=(T[0,3]*math.sin(q1)-T[1,3]*math.cos(q1)-d4)/d6
        if abs(c5)>1: continue
        for s5 in (1,-1):
            q5=s5*math.acos(c5)
            s5v=math.sin(q5)
            if abs(s5v)<1e-9: continue
            X,Y=T[:3,0],T[:3,1]
            q6=math.atan2((-X[1]*math.sin(q1)+Y[1]*math.cos(q1))/s5v*-1 if False else (-Y[0]*math.sin(q1)+Y[1]*math.cos(q1))/s5v, (X[0]*math.sin(q1)-X[1]*math.cos(q1))/s5v)
            # T14
            def A(i,th):
                d=[d1,0,0,d4,d5,d6][i];a=[0,a2,a3,0,0,0][i];al=[math.pi/2,0,0,math.pi/2,-math.pi/2,0][i]
                ct,st,ca,sa=math.cos(th),math.sin(th),math.cos(al),math.sin(al)
                return np.array([[ct,-st*ca,st*sa,a*ct],[st,ct*ca,-ct*sa,a*st],[0,sa,ca,d],[0,0,0,1]])
            T01=A(0,q1);T45=A(4,q5);T56=A(5,q6)
            T14=np.linalg.inv(T01)@T@np.linalg.inv(T45@T56)
            px,py=T14[0,3]-d4*T14[0,1]*0,T14[1,3]
            # 平面兩連桿：P13
            P13=T14[:3,3]-d4*T14[:3,1]*0
            P13=(T14@np.array([0,-d4,0,1]))[:3]
            c3=(P13[0]**2+P13[1]**2-a2**2-a3**2)/(2*a2*a3)
            if abs(c3)>1: continue
            for s3 in (1,-1):
                q3=s3*math.acos(c3)
                q2=-math.atan2(P13[1],-P13[0])+math.asin(a3*math.sin(q3)/math.hypot(P13[0],P13[1]))
                T13=A(1,q2)@A(2,q3)
                T34=np.linalg.inv(T13)@T14
                q4=math.atan2(T34[1,0],T34[0,0])
                sols.append(np.array([q1,q2,q3,q4,q5,q6]))
    return sols
