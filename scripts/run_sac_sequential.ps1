# Sequential SAC expert policy training runner
# Launched as a detached process — survives Claude Code session changes.
# Waits for fetch_slide (PID 73744) to finish, then runs 11 tasks one at a time.

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
Set-Location D:\WOLF

$py      = "D:\miniconda3\envs\wolf\python.exe"
$logDir  = "D:\WOLF\logs"
$artDir  = "D:\WOLF\artifacts"
$runLog  = "$logDir\sequential_runner.log"

function Write-Log($msg) {
    $t = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$t] $msg" | Add-Content $runLog
}

function Run-SacTask($name, $argsStr, $evalLogPath) {
    # Delete stale eval_log so training starts with a clean CSV
    if ($evalLogPath -and (Test-Path $evalLogPath)) {
        Remove-Item $evalLogPath -Force
    }
    $outLog = "$logDir\train_sac_$name.log"
    $errLog = "$logDir\train_sac_${name}_err.log"
    Write-Log "START $name"
    $p = Start-Process -FilePath $py `
        -ArgumentList $argsStr `
        -WorkingDirectory "D:\WOLF" `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError  $errLog `
        -NoNewWindow -Wait -PassThru
    # Merge stderr into main log then remove temp file
    if (Test-Path $errLog) {
        "`n--- stderr ---" | Add-Content $outLog
        Get-Content $errLog | Add-Content $outLog
        Remove-Item $errLog -Force
    }
    Write-Log "END $name (exit=$($p.ExitCode))"
}

# ── Banner ──────────────────────────────────────────────────────────────────
Write-Log "==========================================================="
Write-Log "Sequential SAC training started  (11 tasks)"
Write-Log "==========================================================="

Write-Log "Starting queue immediately (fetch_slide runs in parallel)."

# ── 1. shadow_reach  (1 M steps, gradient_steps=5, dense reward) ─────────
Run-SacTask "shadow_reach" `
    "-m src.expert_policy.train_sac_her --task shadow_reach --policy_type gmm --total_timesteps 1000000 --gradient_steps 5 --warmup_steps 5000 --reward_type dense --eval_freq 10000 --eval_episodes 20 --save_freq 100000 --early_stop_patience 0 --seed 0" `
    "$artDir\Shadow\shadow_reach\expert_policy\eval_log.csv"

# ── 2. adroit_pen  (3 M steps, gradient_steps=10) ───────────────────────
Run-SacTask "adroit_pen" `
    "-m src.expert_policy.train_sac_her --task adroit_pen --policy_type gmm --total_timesteps 3000000 --gradient_steps 10 --warmup_steps 10000 --eval_freq 10000 --eval_episodes 20 --save_freq 250000 --early_stop_patience 0 --seed 0" `
    "$artDir\Adroit\adroit_pen\expert_policy\eval_log.csv"

# ── 3. adroit_door  (3 M steps, gradient_steps=20) ──────────────────────
Run-SacTask "adroit_door" `
    "-m src.expert_policy.train_sac_her --task adroit_door --policy_type gmm --total_timesteps 3000000 --gradient_steps 20 --warmup_steps 10000 --eval_freq 10000 --eval_episodes 20 --save_freq 250000 --early_stop_patience 0 --seed 0" `
    "$artDir\Adroit\adroit_door\expert_policy\eval_log.csv"

# ── 4. adroit_hammer  (3 M steps, gradient_steps=20) ────────────────────
Run-SacTask "adroit_hammer" `
    "-m src.expert_policy.train_sac_her --task adroit_hammer --policy_type gmm --total_timesteps 3000000 --gradient_steps 20 --warmup_steps 10000 --eval_freq 10000 --eval_episodes 20 --save_freq 250000 --early_stop_patience 0 --seed 0" `
    "$artDir\Adroit\adroit_hammer\expert_policy\eval_log.csv"

# ── 5. adroit_relocate  (3 M steps, gradient_steps=10) ──────────────────
Run-SacTask "adroit_relocate" `
    "-m src.expert_policy.train_sac_her --task adroit_relocate --policy_type gmm --total_timesteps 3000000 --gradient_steps 10 --warmup_steps 10000 --eval_freq 10000 --eval_episodes 20 --save_freq 250000 --early_stop_patience 0 --seed 0" `
    "$artDir\Adroit\adroit_relocate\expert_policy\eval_log.csv"

# ── 6. franka_kitchen  (2 M steps, gradient_steps=10) ───────────────────
Run-SacTask "franka_kitchen" `
    "-m src.expert_policy.train_sac_her --task franka_kitchen --policy_type gmm --total_timesteps 2000000 --gradient_steps 10 --warmup_steps 10000 --eval_freq 20000 --eval_episodes 20 --save_freq 200000 --early_stop_patience 0 --seed 0" `
    "$artDir\Franka\franka_kitchen\expert_policy\eval_log.csv"

# ── 7. shadow_manipulate_block  (3 M steps, gradient_steps=20, dense reward) ──
Run-SacTask "shadow_manipulate_block" `
    "-m src.expert_policy.train_sac_her --task shadow_manipulate_block --policy_type gmm --total_timesteps 3000000 --gradient_steps 20 --warmup_steps 10000 --reward_type dense --n_sampled_goals 8 --eval_freq 20000 --eval_episodes 20 --save_freq 500000 --early_stop_patience 0 --seed 0" `
    "$artDir\Shadow\shadow_manipulate_block\expert_policy\eval_log.csv"

# ── 8. shadow_manipulate_egg  (3 M steps, gradient_steps=20, dense reward) ──
Run-SacTask "shadow_manipulate_egg" `
    "-m src.expert_policy.train_sac_her --task shadow_manipulate_egg --policy_type gmm --total_timesteps 3000000 --gradient_steps 20 --warmup_steps 10000 --reward_type dense --n_sampled_goals 8 --eval_freq 20000 --eval_episodes 20 --save_freq 500000 --early_stop_patience 0 --seed 0" `
    "$artDir\Shadow\shadow_manipulate_egg\expert_policy\eval_log.csv"

# ── 9. shadow_manipulate_pen  (5 M steps, gradient_steps=20, dense reward, hardest) ──
Run-SacTask "shadow_manipulate_pen" `
    "-m src.expert_policy.train_sac_her --task shadow_manipulate_pen --policy_type gmm --total_timesteps 5000000 --gradient_steps 20 --warmup_steps 10000 --reward_type dense --n_sampled_goals 8 --eval_freq 20000 --eval_episodes 20 --save_freq 500000 --early_stop_patience 0 --seed 0" `
    "$artDir\Shadow\shadow_manipulate_pen\expert_policy\eval_log.csv"

# ── 10. robosuite_lift  (1 M steps, gradient_steps=1) ────────────────────
Run-SacTask "robosuite_lift" `
    "-m src.expert_policy.train_sac_her --task robosuite_lift --policy_type gaussian --total_timesteps 1000000 --gradient_steps 1 --tau 0.005 --buffer_size 1000000 --warmup_steps 5000 --eval_freq 25000 --eval_episodes 20 --save_freq 200000 --early_stop_patience 5 --early_stop_min_delta 0.02 --early_stop_min_success_rate 0.8 --seed 0" `
    $null

# ── 11. robosuite_pick_place_can  (2 M steps, gradient_steps=1) ──────────
Run-SacTask "robosuite_pick_place_can" `
    "-m src.expert_policy.train_sac_her --task robosuite_pick_place_can --policy_type gaussian --total_timesteps 2000000 --gradient_steps 1 --tau 0.005 --buffer_size 1000000 --warmup_steps 10000 --eval_freq 50000 --eval_episodes 20 --save_freq 500000 --early_stop_patience 5 --early_stop_min_delta 0.02 --early_stop_min_success_rate 0.8 --seed 0" `
    $null

Write-Log "==========================================================="
Write-Log "ALL TASKS COMPLETE"
Write-Log "==========================================================="
