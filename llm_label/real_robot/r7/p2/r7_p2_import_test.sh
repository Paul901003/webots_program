#!/usr/bin/env bash
# r7_p2_import_test.sh — SPEC_R7 §15.3 第 2 步：容器內試 import（不跑 session、不寫檔）。★ 新檔（2026-12-15）。
echo "== 容器內 $(id -un) $(. /etc/os-release; echo $PRETTY_NAME)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "-- 映像 3.10.10 / llava"; ls -la /home/cho/.pyenv/versions/
P=/home/cho/.pyenv/versions
echo "-- grounded_sam（SAM worker）"; $P/grounded_sam/bin/python3 -c "import sys,torch,torchvision,cv2,numpy;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),torchvision.__version__,cv2.__version__,numpy.__version__)"
echo "-- webots_visual_hull（主 worker）"; $P/webots_visual_hull/bin/python3 -c "import sys,torch,open_clip,trimesh,fcl,scipy,networkx,cv2,numpy;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),open_clip.__version__,trimesh.__version__,numpy.__version__)"
echo "-- mvsa（MVS worker）"; /home/cho/.venvs/mvsa/bin/python -c "import sys,torch,kornia,lightning,moviepy;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),kornia.__version__,lightning.__version__)"
echo "-- llava（規劃，映像內）"; $P/llava/bin/python3 -c "import sys,torch,transformers,networkx;print(sys.version.split()[0],torch.__version__,transformers.__version__)"
echo "-- ROS"; bash -c "source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && ros2 pkg prefix ur_description && ros2 pkg prefix ur5e_2f140_planning"
echo "== 完成"
