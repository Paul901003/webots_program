# llm_label/real_robot/docker/Dockerfile — 實機電腦（3090）上跑 ROS2 Jazzy＋MoveIt＋UR 驅動的容器（SPEC_real_robot_port.md §6 方案 A）。★ 新檔。
# 只放 ROS 端（move_group、檢查器／oracle、UR／Robotiq 驅動、執行程式）；感知（SAM／hull／CLIP／GNN）在容器外跑。
# 版本：本機（Ubuntu 24.04）為 moveit 2.12.4、ros2_control 4.44.0、ur_description 3.5.0（2026-04-12 建）。
#   apt 只能裝當下最新版，可能與本機不同 → 建好後必須先做一致性檢查（同幾題檢查器結果與本機逐題相同）才可用。
# 程式碼不放進映像：執行時把 repo 掛到與本機相同的路徑（/home/cho/webots_program、/home/cho/webots_program_arm），
#   因為 launch 檔與腳本寫死了這些路徑。
# 建置：sudo docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t llm-arm-jazzy llm_label/real_robot/docker
FROM osrf/ros:jazzy-desktop

ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit \
      ros-jazzy-ur \
      ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
      ros-jazzy-xacro \
      python3-pip python3-venv python3-numpy python3-scipy \
      git curl iproute2 \
    && rm -rf /var/lib/apt/lists/*

# 使用者與主機同 UID（掛載目錄寫出的檔案歸屬正確）；路徑 /home/cho 與本機相同。
RUN (getent group ${GID} || groupadd -g ${GID} cho) && \
    (id -u ${UID} >/dev/null 2>&1 && usermod -l cho -d /home/cho -m $(id -un ${UID}) || useradd -m -u ${UID} -g ${GID} -d /home/cho -s /bin/bash cho)

# 檢查器／oracle／規劃腳本用的 Python 套件：venv 繼承系統套件（取得 rclpy），其餘照本機版本。
# 本機 llava 環境：transformers 5.17.0（tokenizer 用於 prompt token 數斷言）。
USER cho
RUN python3 -m venv --system-site-packages /home/cho/venv && \
    /home/cho/venv/bin/pip install --no-cache-dir trimesh python-fcl networkx "transformers==5.17.0"

WORKDIR /home/cho
CMD ["bash"]
