# URSim 第一次執行：暫停中（2026-11-27 記）

狀態：規格 SPEC_ursim_exec.md 已確認（使用者「好」）；程式 exec_traj_ursim.py（sha ee643571…）、ursim_run.sh（sha 49dec294…）
已傳到 3090 且 sha256 與本機一致；3090 唯讀預查全過（192.168.56.x 未占用、無 ursim_net／ursim 容器、ufw inactive、有 curl）。
使用者 11-27：「URSIM先記著」→ 先做新實例夾取驗證，URSim 之後再跑。

## 下次要跑的指令（3090，neaf-3090）
```bash
hostname && cd /home/cho/webots_program_arm \
&& sudo docker run --rm llm-arm-jazzy-py310c bash -c 'source /opt/ros/jazzy/setup.bash; cat $(ros2 pkg prefix ur_client_library)/lib/ur_client_library/start_ursim.sh' > ~/start_ursim.sh \
&& sha256sum ~/start_ursim.sh \
&& sudo bash ~/start_ursim.sh -m ur5e -d -f "-p 127.0.0.1:5900:5900 -p 127.0.0.1:6080:6080" \
&& echo "== 等 URSim 開機" && for i in $(seq 1 90); do (echo > /dev/tcp/$URSIM_IP/30004) 2>/dev/null && (echo > /dev/tcp/$URSIM_IP/29999) 2>/dev/null && break; sleep 2; done; sleep 10 \
; echo "== URSim 版本" && sudo docker image inspect universalrobots/ursim_e-series:latest --format '{{.Id}} {{index .RepoDigests 0}}' \
&& (exec 3<>/dev/tcp/$URSIM_IP/29999; read -t 5 l <&3; echo "$l"; echo PolyscopeVersion >&3; read -t 5 l <&3; echo "$l") \
&& read -p "URSim 已起來。要看畫面請在 3090 瀏覽器開 http://$URSIM_IP:6080/vnc.html ，準備好按 Enter 開始送軌跡…" \
&& sudo docker run --rm --network host \
  -v /home/cho/webots_program_arm:/home/cho/webots_program_arm \
  -v /home/cho/webots_program_arm:/home/cho/webots_program \
  llm-arm-jazzy-py310c bash /home/cho/webots_program_arm/llm_label/real_robot/ursim_run.sh nb3_0141_r1_a \
    --task data/eval/llm_label_plan_formal_pp_v5c/nb3_scene0141/00c38940f3986d4c.json --round 1 \
  2>&1 | tee ~/ursim_nb3_0141_r1_a.log | grep -vE "Unknown tag"; \
echo "== 關 URSim"; sudo docker stop ursim
```
- 不在 3090 前面時，本機先開：`ssh -p 605 -N -L 6080:127.0.0.1:6080 cho@$HOST_3090`，瀏覽器開 http://localhost:6080/vnc.html。
- 估時：首次下載 URSim 映像＋URCap 5–10 分鐘（待驗證），開機約 1 分鐘，軌跡約 1 分鐘。
- 要看：URSim 版本兩行、power_on／brake_release 為 success=True、每段 error_code=0 與誤差度數；有 [FAIL] 貼前後輸出。
- 跑完把 runs/ursim_nb3_0141_r1_a.json、runs/ursim_nb3_0141_r1_a_driver.log、~/ursim_nb3_0141_r1_a.log 用 scp -P 605 拿回本機，結果寫進 SPEC_ursim_exec.md。
