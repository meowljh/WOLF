@echo off
setlocal

set "PYTHONUNBUFFERED=1"
set "PY=D:\miniconda3\envs\wolf\python.exe"
set "WOLF=D:\WOLF"
set "LOG=D:\WOLF\logs"
set "ART=D:\WOLF\artifacts"

cd /d D:\WOLF

echo [%DATE% %TIME%] ============================================================ >> "%LOG%\sequential_runner.log"
echo [%DATE% %TIME%] Sequential SAC training started (11 tasks) >> "%LOG%\sequential_runner.log"
echo [%DATE% %TIME%] ============================================================ >> "%LOG%\sequential_runner.log"

REM ---- Wait for fetch_slide (PID 73744) to finish ----
:wait_fetch_slide
tasklist /FI "PID eq 73744" 2>NUL | find "73744" >NUL
if %ERRORLEVEL% EQU 0 (
    echo [%DATE% %TIME%] fetch_slide (PID 73744) still running, waiting 120s... >> "%LOG%\sequential_runner.log"
    timeout /t 120 /nobreak >NUL
    goto wait_fetch_slide
)
echo [%DATE% %TIME%] fetch_slide done. Starting queue. >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 1. shadow_reach  (1M steps, gradient_steps=5)
REM ================================================================
del /f /q "%ART%\Shadow\shadow_reach\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START shadow_reach >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task shadow_reach ^
    --policy_type gmm ^
    --total_timesteps 1000000 ^
    --gradient_steps 5 ^
    --warmup_steps 5000 ^
    --eval_freq 10000 ^
    --eval_episodes 20 ^
    --save_freq 100000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_shadow_reach.log" 2>&1
echo [%DATE% %TIME%] END shadow_reach >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 2. adroit_pen  (3M steps, gradient_steps=10)
REM ================================================================
del /f /q "%ART%\Adroit\adroit_pen\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START adroit_pen >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task adroit_pen ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 10 ^
    --warmup_steps 10000 ^
    --eval_freq 10000 ^
    --eval_episodes 20 ^
    --save_freq 250000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_adroit_pen.log" 2>&1
echo [%DATE% %TIME%] END adroit_pen >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 3. adroit_door  (3M steps, gradient_steps=20)
REM ================================================================
del /f /q "%ART%\Adroit\adroit_door\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START adroit_door >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task adroit_door ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 20 ^
    --warmup_steps 10000 ^
    --eval_freq 10000 ^
    --eval_episodes 20 ^
    --save_freq 250000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_adroit_door.log" 2>&1
echo [%DATE% %TIME%] END adroit_door >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 4. adroit_hammer  (3M steps, gradient_steps=20)
REM ================================================================
del /f /q "%ART%\Adroit\adroit_hammer\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START adroit_hammer >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task adroit_hammer ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 20 ^
    --warmup_steps 10000 ^
    --eval_freq 10000 ^
    --eval_episodes 20 ^
    --save_freq 250000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_adroit_hammer.log" 2>&1
echo [%DATE% %TIME%] END adroit_hammer >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 5. adroit_relocate  (3M steps, gradient_steps=10)
REM ================================================================
del /f /q "%ART%\Adroit\adroit_relocate\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START adroit_relocate >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task adroit_relocate ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 10 ^
    --warmup_steps 10000 ^
    --eval_freq 10000 ^
    --eval_episodes 20 ^
    --save_freq 250000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_adroit_relocate.log" 2>&1
echo [%DATE% %TIME%] END adroit_relocate >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 6. franka_kitchen  (2M steps, gradient_steps=10)
REM ================================================================
del /f /q "%ART%\Franka\franka_kitchen\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START franka_kitchen >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task franka_kitchen ^
    --policy_type gmm ^
    --total_timesteps 2000000 ^
    --gradient_steps 10 ^
    --warmup_steps 10000 ^
    --eval_freq 20000 ^
    --eval_episodes 20 ^
    --save_freq 200000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_franka_kitchen.log" 2>&1
echo [%DATE% %TIME%] END franka_kitchen >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 7. shadow_manipulate_block  (3M steps, gradient_steps=20)
REM ================================================================
del /f /q "%ART%\Shadow\shadow_manipulate_block\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START shadow_manipulate_block >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task shadow_manipulate_block ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 20 ^
    --warmup_steps 10000 ^
    --n_sampled_goals 8 ^
    --eval_freq 20000 ^
    --eval_episodes 20 ^
    --save_freq 500000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_shadow_manipulate_block.log" 2>&1
echo [%DATE% %TIME%] END shadow_manipulate_block >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 8. shadow_manipulate_egg  (3M steps, gradient_steps=20)
REM ================================================================
del /f /q "%ART%\Shadow\shadow_manipulate_egg\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START shadow_manipulate_egg >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task shadow_manipulate_egg ^
    --policy_type gmm ^
    --total_timesteps 3000000 ^
    --gradient_steps 20 ^
    --warmup_steps 10000 ^
    --n_sampled_goals 8 ^
    --eval_freq 20000 ^
    --eval_episodes 20 ^
    --save_freq 500000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_shadow_manipulate_egg.log" 2>&1
echo [%DATE% %TIME%] END shadow_manipulate_egg >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 9. shadow_manipulate_pen  (5M steps, gradient_steps=20, hardest)
REM ================================================================
del /f /q "%ART%\Shadow\shadow_manipulate_pen\expert_policy\eval_log.csv" 2>NUL
echo [%DATE% %TIME%] START shadow_manipulate_pen >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task shadow_manipulate_pen ^
    --policy_type gmm ^
    --total_timesteps 5000000 ^
    --gradient_steps 20 ^
    --warmup_steps 10000 ^
    --n_sampled_goals 8 ^
    --eval_freq 20000 ^
    --eval_episodes 20 ^
    --save_freq 500000 ^
    --early_stop_patience 0 ^
    --seed 0 >> "%LOG%\train_sac_shadow_manipulate_pen.log" 2>&1
echo [%DATE% %TIME%] END shadow_manipulate_pen >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 10. robosuite_lift  (1M steps, gradient_steps=1)
REM ================================================================
echo [%DATE% %TIME%] START robosuite_lift >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task robosuite_lift ^
    --policy_type gaussian ^
    --total_timesteps 1000000 ^
    --gradient_steps 1 ^
    --tau 0.005 ^
    --buffer_size 1000000 ^
    --warmup_steps 5000 ^
    --eval_freq 25000 ^
    --eval_episodes 20 ^
    --save_freq 200000 ^
    --early_stop_patience 5 ^
    --early_stop_min_delta 0.02 ^
    --early_stop_min_success_rate 0.8 ^
    --seed 0 >> "%LOG%\train_sac_robosuite_lift.log" 2>&1
echo [%DATE% %TIME%] END robosuite_lift >> "%LOG%\sequential_runner.log"

REM ================================================================
REM 11. robosuite_pick_place_can  (2M steps, gradient_steps=1)
REM ================================================================
echo [%DATE% %TIME%] START robosuite_pick_place_can >> "%LOG%\sequential_runner.log"
%PY% -m src.expert_policy.train_sac_her ^
    --task robosuite_pick_place_can ^
    --policy_type gaussian ^
    --total_timesteps 2000000 ^
    --gradient_steps 1 ^
    --tau 0.005 ^
    --buffer_size 1000000 ^
    --warmup_steps 10000 ^
    --eval_freq 50000 ^
    --eval_episodes 20 ^
    --save_freq 500000 ^
    --early_stop_patience 5 ^
    --early_stop_min_delta 0.02 ^
    --early_stop_min_success_rate 0.8 ^
    --seed 0 >> "%LOG%\train_sac_robosuite_pick_place_can.log" 2>&1
echo [%DATE% %TIME%] END robosuite_pick_place_can >> "%LOG%\sequential_runner.log"

echo [%DATE% %TIME%] ============================================================ >> "%LOG%\sequential_runner.log"
echo [%DATE% %TIME%] ALL TASKS COMPLETE >> "%LOG%\sequential_runner.log"
echo [%DATE% %TIME%] ============================================================ >> "%LOG%\sequential_runner.log"

endlocal
