"""sg_dir_sv.py — 前後左右規則（SceneVerse 式，使用者 2026-11-17 確認）。GT 與預測場景圖共用。
出處：SceneVerse（Jia et al., ECCV 2024）補充 A.2 Algorithm 1（方向只在同一支撐物上的物體之間算）＋官方程式
  preprocess/ssg/relationships/proximity.py 第 5–44 行（質心連線角度分區，每對只給一個方向）。
規則：
  (1) 只在「桌面層」物體之間給方向：桌面層＝不是任何 on(X, ·) 的 X（不在別的物體上面）。
  (2) 每對 (i, j) 只給一個方向：dx＝x_i−x_j、dy＝y_i−y_j（用四捨五入 0.1 mm 後的質心）。
      |dx| ≥ |dy| → 前後：dx>0 則 i 在 j 前（front_back[i][j]=1、[j][i]=2），dx<0 反之；
      |dx| < |dy| → 左右：dy>0 則 i 在 j 左（left_right[i][j]=1、[j][i]=2），dy<0 反之。
      dx＝dy＝0 不給。|dx|＝|dy| 歸前後（本專案自訂；SceneVerse 程式以 round(角度/30) 分區，未明確處理）。
  世界座標：前＝+x、右＝−y（使用者 2026-11-08，同 plan_llava_g17.dir_states）。無公分門檻。
不採用：SceneVerse 底面矩形角落重疊→close to／under（論文未載、單向檢查、under 實寫成互相矛盾的 above，proximity.py 第 80–91 行＋ssg_utils.generate_relation）；
  幾點鐘方向與遠近（1.5 倍半對角線，論文未載）；相機角度旋轉。
"""
import numpy as np


def directions(cents, on):
    """cents: [[x, y, z], ...]（已四捨五入）；on: N×N（on[i][j]=1：i 在 j 上）。回傳 (front_back, left_right) N×N int。"""
    N = len(cents); on = np.asarray(on)
    table = [i for i in range(N) if not on[i].any()]
    fb = np.zeros((N, N), int); lr = np.zeros((N, N), int)
    for a in range(len(table)):
        for b in range(a + 1, len(table)):
            i, j = table[a], table[b]
            dx = cents[i][0] - cents[j][0]; dy = cents[i][1] - cents[j][1]
            if dx == 0 and dy == 0:
                continue
            if abs(dx) >= abs(dy):
                fb[i, j], fb[j, i] = (1, 2) if dx > 0 else (2, 1)
            else:
                lr[i, j], lr[j, i] = (1, 2) if dy > 0 else (2, 1)
    return fb, lr, table


LEGEND = dict(on="on[A][B]=1: A 在 B 上",
              front_back="[A][B]: 0 無/1 A在B前/2 A在B後（前＝+x）；只在桌面層物體之間、每對只給前後或左右其一（sg_dir_sv.py）",
              left_right="[A][B]: 0 無/1 A在B左/2 A在B右（右＝−y）；只在桌面層物體之間、每對只給前後或左右其一（sg_dir_sv.py）")
