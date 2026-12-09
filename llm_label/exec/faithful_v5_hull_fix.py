"""faithful_v5_hull_fix.py — faithful_v5_hull.Server 修正版（使用者 2026-11-22「好」）。★ 新檔；faithful_v5_hull.py 不改。
修正：v5 的 "scene" 先把 objects 記進 self.mesh／box，送出後再把 remove 的 id 刪掉；
  同一個 id 同時在 remove 與 objects（grasp_oracle_pp_lazyapproach.py:142 抬起後 S.scene([objs_all[x]], [oid]) 換回原網格）時，
  剛記下的網格被刪 → 下一次 detach 同一物體 self.mesh[oid] KeyError（nb3_scene0159 實際觸發，hull 版與凸塊配對版相同）。
  改為：先刪 remove 的 id，再記 objects，再送出（送給 MoveIt 的內容與順序不變）。其餘全同 v5。
"""
import numpy as np

import faithful_v5_hull as F5H

F4 = F5H.F4


class Server(F5H.Server):
    def rpc(self, **d):
        if d.get("cmd") == "scene":
            for rid in d.get("remove", []):
                self.size_now.pop(rid, None); self.mesh.pop(rid, None); self.box.pop(rid, None)
            for o in d.get("objects", []):
                V = np.asarray(o["vertices"], float)
                self.mesh[o["id"]] = V; self.box[o["id"]] = F4.bbox_of(V)
            r = self._send_mesh(d.get("objects", []), d.get("remove", []))
            return dict(ok=True, world=r["world"])
        return F5H.Server.rpc(self, **d)
