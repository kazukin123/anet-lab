"""RFD0221 受入 13 の既定構成を、専用の出力先で起動する。"""
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[5]
    config_dir = root / "apps/runner/config"
    output = root / ".scratch/rfd0221"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "default-run.txt"
    # Run の連鎖と評価条件は Atari.txt から継承する。CLI には報酬と出力先だけを渡す。
    path.write_text(
        f"$include <{config_dir.as_posix()}/_main.txt>\n"
        f"$include <{config_dir.as_posix()}/Atari.txt>\n", encoding="utf-8")
    runner = root / "apps/runner/bin/Release/AnetRLRunner.exe"
    return subprocess.run([
        str(runner), "--config", str(path), "AtariEnv.reward.mode=raw",
        "AtariEnv.reward.raw.life_loss=-10", "app.run_name=run_{t}_tmp_rfd0221_default",
        f"app.runs_dir={(output / 'runs').as_posix()}",
    ], cwd=root / "apps/runner").returncode


if __name__ == "__main__":
    raise SystemExit(main())
