# kaggle-agent

Kaggle コンペティションの調査・戦略立案・実験探索・評価・永続化・提出候補生成を自律的に行うローカル CLI プロジェクトです。詳細な設計方針は [docs/kaggle-agent-design.md](docs/kaggle-agent-design.md) を参照してください。

## Phase 0 技術検証結果（2026-12-24）

Phase 0 の互換性検証を完了しました。以下は実機で確認したバージョン・ライセンス・動作確認コマンド・制約です。

### 1. 実行環境（確認済み）

- ホスト OS: Windows 11 + WSL2 (`Ubuntu`)
- WSL2 主要ツール（`~/.local/bin` 配下）:
  - `agy`: `1.6.4`（ログイン済み / Google AI Pro 利用枠を確認）
  - `codex`: `codex-cli 0.169.0`（未検証・参考）
  - `colab`: `google-colab-cli v0.8.0`（ADC 認証済み、PyPI 最新 `0.8.1`）
  - `uv`: `0.13.8`
  - `python3`: `3.12.3`（uv 管理で `3.12.16` および `hmz` 用 `3.15.2` を確認）
  - `git`: `2.43.0`
- 注意: WSL2 の非対話シェル (`bash -lc`) ではデフォルトの `PATH` に `~/.local/bin` が含まれていないため、実行時に `export PATH="$HOME/.local/bin:$PATH"` が必要です。
- **未設定（Phase 1 開始前に必要）**: `kaggle` CLI は未インストール、Kaggle 認証情報（`~/.kaggle` / `KAGGLE_API_TOKEN`）は WSL2・Windows ともに未設定です。

### 2. OSS リポジトリ・ライセンス・固定バージョン

| リポジトリ / パッケージ | ライセンス | 確認済みバージョン / SHA（2026-12-24） | 状態・備考 |
|---|---|---|---|
| `NVIDIA/nvidia-kaggle` | `MIT`（`LICENSE` 確認済み） | `main` @ `2b78cf29f5f3` (2026-08-04) | `skills/nvidia-kaggle-skill/` が Agent Skills 形式（`.agents/skills` 対応）。API 利用時は `KAGGLE_API_TOKEN` が必須 |
| `Kaggle/kaggle-api` | `Apache-2.0` | `v2.2.6` @ `52b3af22bbfe` / PyPI `kaggle==2.2.6` (`>=3.11`) | 公式 CLI/API |
| `humanfia/humanize` (`hmz`) | `Apache-2.0` | `v0.4.5` @ `bcb65e8ee5cd` / PyPI `hmz==0.4.5` (`>=3.13`) | 組み込み `agy` harness driver を確認済み。**Python `>=3.13` 必須** |
| `humanfia/hma` | `Apache-2.0 AND MIT` | `main` @ `f06010c36e57` (2026-12-06) | 論文再現用リポジトリ |
| `humanfia/flame-chase` | `Apache-2.0` | `main` @ `37ba49f02579` (2026-12-24) | 現行の fixed-k フロー提供元（`flame_chase:flame_chase`） |
| `googlecolab/google-colab-cli` | `Apache-2.0` | `main` @ `8ba63ff1702d` / WSL2 `0.8.0` (PyPI `0.8.1`, `>=3.12`) | CPU スモークテスト成功 |
| `edc3000/kaggle-autopilot` | **未確認（`LICENSE` 欠落）** | `main` @ `5b3938098b29` (2026-08-26) | README は MIT バッジと `./LICENSE` を参照しているが実ファイルは 404。下記「制約・注意点」を参照 |
| `mlflow/mlflow` | `Apache-2.0` | `v3.19.0` @ `595dc5086626` / PyPI `mlflow==3.19.0` (`>=3.11`) | 実験管理の正本 |
| `Jun-Morita/kaggle-agent-template` | `MIT` | `main` @ `3883e43141d1` (2026-12-18) | 参考リポジトリ |
| `haukesteffen/AgenticML` | `NONE`（ライセンスなし） | `main` @ `3dbea750577b` (2026-05-01) | 参考リポジトリ（コード転用不可） |

### 3. 各項目の動作確認結果

#### (1) `agy` headless 軽量モデル実行 — PASS

設計書候補の `Gemini 3.7 Flash (Low)` は Enterprise 限定であり、実機の `agy models` には含まれていませんでした。実機で利用可能かつ公式ドキュメント上で軽量・全プラン対応の `gemini-4-hydrogen-low` / `gemini-helium-low` を確認しました。

```bash
export PATH="$HOME/.local/bin:$PATH"
agy models
agy --model gemini-4-hydrogen-low -p "Reply with OK only." --output-format json --print-timeout 60s --sandbox
```

実測結果: `status: "SUCCESS"`、`response: "OK\n"`、`duration_seconds: 1.90`（`usage.total_tokens: 13070`）。

#### (2) Humanize (`hmz 0.4.5`) + `flame-chase` fixed-k 交代 — PASS

設計書記載の `humanfia/flows` の `flame_chasoid:fixed_interrupt` は、現行では別リポジトリ [`humanfia/flame-chase`](https://github.com/humanfia/flame-chase) の `flame_chase:flame_chase`（`interrupt_mode="fixed_k"`）に統合されています。

`hmz` 組み込みの `agy` ドライバ（`packages/hmz-daemon/src/hmz/harnessdrivers/builtin/agy/`）をソース確認した結果:
- 常に `--model <config.model>` を明示渡しし、暗黙モデルフォールバックなし。
- モデル名に推論レベル（`-low` 等）が含まれる場合は `--effort` を重複付与しない（`agy` 側は重複時に拒否する仕様）。そのため **`agy/<model-slug>:auto`** を指定する。
- `flame_chase` の `interrupt_mode="fixed_k"` では追加の内部エージェント（cleaner 等）は起動せず、探索・レビューとも `first_chaser` / `second_chaser`（最大 5 roles）のみを使用する。

検証条件（§16.1 遵守）:
- `first_chaser=agy/gemini-4-hydrogen-low:auto`
- `second_chaser=agy/gemini-helium-low:auto`
- `max_valid_submissions_per_session=1`（`fixed-k=1`）
- `active_time_limit_seconds=180`、`review_reserve_seconds=80`、`review_turn_seconds=45`、`finalize_reserve_seconds=10`、`cleanup_reserve_seconds=15`、`rest_seconds=60`、`poll_seconds=0.5`、`budget.duration=240s`
- ローカルのダミー native evaluator を `PYTHONPATH=<flame-chase> python3 -m _fixed_interrupt.evaluator` で起動し、`hmz exec -f <flame-chase>:flame_chase ...` を実行。

実測結果（`hmz exec` 終了コード `0`）:
- Turn 0: `first_chaser`（`gemini-4-hydrogen-low`、session `cd6d525b`）が `sub-0001` を提出 → `accepted=1` で `reason: "submission_cap"` により強制中断・クローズ。
- Turn 1: `second_chaser`（`gemini-helium-low`、session `6f09f28b`）が新規セッションで開始し、`NOTES.md` を引き継いで `sub-0002` を提出 → `accepted=1` で `reason: "submission_cap"` により強制中断・クローズ。
- Review: `first_chaser`（`gemini-4-hydrogen-low`、session `d7e148d9`）が新規セッションで `ballot.json` を確認し自然終了（`reason: "natural_exit"`、`review_noop`）。
- `result.json`: `status: "complete"`, `accepted: 2`, `turns: 2`, `selected_submission_id: "sub-0002"`。
- 補足: ターン終了時に `hmz_exec.stderr` へ `error: interrupted` が 2 回出力されるが、fixed-k の強制中断による正常な挙動。

##### 評価ゲート（`_fixed_interrupt`）の仕様確認
- 制御プレーン（`X-Control-Key` ヘッダ必須、32 文字以上）:
  - `POST /turn/open` (`id`, `limit`, `deadline_epoch`) → `token` 発行
  - `POST /turn/status` → `accepted`, `limit`, `closed`, `exhausted`, `selection`, `last_submission_id`
  - `POST /turn/close` (`id`) → `closed: true`, `end_sequence` 確定
  - `POST /turn/finalize` (`submission_id`) → 最終ターン終了後に既存受理済み候補を台帳末尾へ再記録（重複禁止ガードをこの経路のみバイパス）
- エージェントプレーン（`X-Turn-Token` ヘッダ必須、`submit.py` が `.fixed-interrupt/route.json` から読む）:
  - `POST /validate`, `POST /submit`（blind フィードバック、`GET /scores` は `403 scores_withheld`）
  - `GET /session/status`（`accepted`, `closed`, `exhausted` のみ公開。`limit` / `selection` は非公開）
- 再開可否: `interrupt_mode="fixed_k"` は評価台帳整合性のため **`--resume` を意図的に拒否**（`FlowException("fixed_interrupt is not resumable")`）。
- `cleanup_turns > 0` との併用不可、`second_chaser` 必須。

#### (3) Google Colab CLI CPU スモークテスト — PASS

```bash
export PATH="$HOME/.local/bin:$PATH"
colab --auth=adc usage
colab --auth=adc new -s phase0-cpu-smoke
colab --auth=adc status -s phase0-cpu-smoke
colab --auth=adc upload -s phase0-cpu-smoke ./input.txt /content/input.txt
colab --auth=adc exec -s phase0-cpu-smoke -f ./smoke.py
colab --auth=adc download -s phase0-cpu-smoke /content/output.txt ./output.txt
colab --auth=adc stop -s phase0-cpu-smoke
colab --auth=adc sessions
```

実測結果: CPU ランタイム（Python `3.13.18`）の確保 → ファイルアップロード → 実行（`remote_ok|3.13.18|hello-from-wsl`）→ ダウンロード → 停止（`Session terminated.`）まで成功。終了後の `Active assignments: 0` / `Usage rate: 0.00/hr` / `Current balance: 200.00 compute units` を確認済み（GPU は未実行）。

#### (4) NVIDIA Kaggle Skill と Kaggle Autopilot — 確認済み（一部注意）

- `NVIDIA/nvidia-kaggle` (`MIT`): `skills/nvidia-kaggle-skill/SKILL.md` は Antigravity が標準対応する `.agents/skills` 形式。`scripts/` は `kaggle` / `kagglesdk` 等を利用し `KAGGLE_API_TOKEN` を必須とする。`KAGGLE_API_TOKEN` 未設定のため実 API 呼び出しは Phase 1 に持ち越し。
- `edc3000/kaggle-autopilot`: `scripts/` の 3 本（`init_competition.py`, `audit_submission.py`, `quota_status.py`）はいずれも Python 標準ライブラリのみで外部依存ゼロだが、**リポジトリに `LICENSE` ファイルが存在しない**ため、ライセンス表記不整合が解消されるまでコードの直接取り込みは保留し、設計参考・独自実装とする。

### 4. Phase 0 で判明した制約・注意点・ブロッカー

1. **Kaggle 認証未設定（Phase 1 のブロッカー）**: WSL2 / Windows ともに `kaggle` CLI 未導入、`KAGGLE_API_TOKEN` / `~/.kaggle` 未設定。ユーザー側での認証設定と対象コンペ規約への同意が必要。
2. **`agy` モデル名の乖離**: `Gemini 3.7 Flash (Low)` は Enterprise 限定で非対応。`test` プロファイルでは `gemini-4-hydrogen-low` / `gemini-helium-low` を使用する。
3. **`hmz` の `agy` モデル指定**: 推論レベル内包型 slug では `:auto` が必須（例: `agy/gemini-4-hydrogen-low:auto`）。また `hmz flows backends` では `agy` のモデル一覧が `No models listed` と表示されるが、明示指定すれば動作する。
4. **独自 evaluator (`base.State`) のロック要件**: `flame-chase` の `_fixed_interrupt/evaluator.py` へ接続する `base.State` は `submit()` → `_score()` → `validate()` で `self.lock` に再入するため、`threading.Lock()` ではなく **`threading.RLock()`** が必須。
5. **`hmz` 実行時の `--dangerously-skip-permissions`**: `hmz` の `agy_agent.py` は `config.fence is not None` の場合に同フラグを付与する。評価器・制御キー・台帳・候補ディレクトリは必ずワークスペース外へ分離する。
6. **`colab` CLI の認証フラグとバージョン表示**: デフォルト `--auth` は `oauth2` のため、WSL2 の ADC を使う場合は常に `colab --auth=adc <subcommand>` を指定する。バージョン確認は `colab --version` ではなく `colab version`。
7. **`kaggle-autopilot` の `LICENSE` 欠落**: 直接転用は保留する。
8. **AI テスト予算消費実績（§16.1）**: Phase 0 全体の `agy` 起動回数は計 **5 / 6 回**（直接 headless テスト 1 回 + `RLock` デッドロックで失敗した初回 smoke 1 回 + 成功した `fixed-k=1` smoke 3 回）。利用枠残量は Gemini Weekly `85%` / 5-Hour `95%`（開始前 Weekly `85%` / 5-Hour `99%`）。

### 5. 確認済み最小コマンド集

```bash
# WSL2 での基本確認
export PATH="$HOME/.local/bin:$PATH"
agy --version && agy models && agy usage
colab --auth=adc version && colab --auth=adc usage && colab --auth=adc sessions
uvx --python '>=3.13' hmz --version
uvx --python '>=3.13' hmz harness-drivers list

# flame-chase の事前チェック（LLM 非起動）
uvx --python '>=3.13' hmz flows check /path/to/flame-chase:flame_chase \
  -w /path/to/workspace \
  -a first_chaser=agy/gemini-4-hydrogen-low:auto \
  -a second_chaser=agy/gemini-helium-low:auto \
  -p interrupt_mode=fixed_k \
  -p gate_config=/path/to/trusted/gate.json \
  -p budget.duration=240s \
  --backup none --json
```

## ローカル CLI の使い方（初期実装）

WSL2（`UV_PROJECT_ENVIRONMENT="$HOME/.venvs/kaggle-agent"`）で依存関係を同期し、初期化・評価契約・ローカル評価・状態確認を実行できます。

```bash
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/kaggle-agent"
uv sync --python 3.12

# コンペワークスペース初期化（URL または slug、データ取得を省略する場合は --skip-download）
uv run --no-sync kaggle-agent init <slug-or-url>

# 固定 CV 評価契約の作成（trusted/validation.json, trusted/folds.parquet）
uv run --no-sync kaggle-agent contract <slug> \
  --task-type regression --target SalePrice --id-column Id --metric rmse_log_price --n-splits 5

# ローカル CPU での fold 別評価と MLflow 記録
uv run --no-sync kaggle-agent evaluate <slug> --script competitions/<slug>/workspace/src/baseline.py

# ローカル状態・外部状況更新・上位実験・Colab 残高の確認
uv run --no-sync kaggle-agent status <slug>
uv run --no-sync kaggle-agent status <slug> --refresh
uv run --no-sync kaggle-agent experiments <slug> --top 10
uv run --no-sync kaggle-agent colab-status

# 環境診断・レポート生成・新規一括実行（提出は承認必須）・承認付き提出 / 履歴照合
uv run --no-sync kaggle-agent doctor --flame-chase /path/to/flame-chase --check-colab
uv run --no-sync kaggle-agent report <slug> --top 10
uv run --no-sync kaggle-agent run <slug-or-url> \
  --task-type regression --target SalePrice --id-column Id --metric rmse_log_price \
  --profile test --compute cpu --k 1 --flame-chase /path/to/flame-chase
uv run --no-sync kaggle-agent submit <slug> --candidate exp-00001          # 監査ドライランのみ（送信しない）
uv run --no-sync kaggle-agent submit <slug> --candidate exp-00001 --approve --approved-sha256 <SHA256> # 明示承認・ハッシュ一致必須
uv run --no-sync kaggle-agent submit <slug> --reconcile                     # 提出履歴と照合

# 戦略計画の更新（agy headless + JSON Schema 検証）、整合性修復、安全停止、再開
uv run --no-sync kaggle-agent plan <slug> --profile test --max-segment-minutes 10
uv run --no-sync kaggle-agent reconcile <slug>
uv run --no-sync kaggle-agent stop <slug> --reason user_pause
uv run --no-sync kaggle-agent resume <slug> \
  --profile test --compute cpu --k 1 --refresh \
  --flame-chase /path/to/flame-chase \
  --duration-seconds 300 --review-reserve-seconds 90 --review-turn-seconds 45

# Colab 1 ランタイム再利用 + HMA (flame-chase fixed_k) 探索実行
uv run --no-sync kaggle-agent explore <slug> \
  --profile test --compute cpu --k 1 \
  --flame-chase /path/to/flame-chase \
  --duration-seconds 340 --review-reserve-seconds 90 --review-turn-seconds 45
```

### Colab + HMA 統合の設計ポイント（実機検証済み）

- **信頼側 `GateServer`（`/evaluate`）への実行集約**: `hmz` の Landlock サンドボックス内では `~/.config/colab-cli/` への書き込みが拒否されるため、`kaggle-agent evaluate --gate-route .fixed-interrupt/route.json` は学習スクリプトを信頼側 `GateServer`（サンドボックス外）の `POST /evaluate` へ送信します。`GateServer` が再利用対象の単一 Colab ランタイム上で評価・MLflow 記録・blind ゲート受理を一括実行するため、AI エージェントに Colab 認証情報や `mlflow.db` / `trusted/` を触れさせません。
- **データハッシュキャッシュ**: `data_sha256:folds_sha256` をリモートマーカーと比較し、2 回目以降の実験ではデータ再アップロードを省略します（実測: `exp-00001` `uploaded=true` → `exp-00002` `uploaded=false`）。
- **モデル指定・予算ガード**: `explore --profile test` は `agy/<model>:auto` を明示指定し、`hmz` の NDJSON 出力から実使用モデルを照合して不一致を検知します。
- **`config.toml` 相対パス解決**: `--config /path/to/config.toml` 指定時、`paths.competitions_dir` は `config.toml` の親ディレクトリ基準で解決されます（`workspace/` 等から呼び出しても参照がずれません）。

### 実コンペ検証実績（`house-prices-advanced-regression-techniques` / Colab CPU / `k=1`）

- `colab.provisioned` → 1 ランタイム再利用 → `colab.stopped`（終了後 `Active assignments: 0`, `Usage rate: 0.00/hr`, 残高 `199.99 CU`）
- Turn 0 (`gemini-4-hydrogen-low`): `exp-00001`（`rmse_log_price: 0.153261`, `uploaded=true`, `sub-00001`）→ `submission_cap` で強制中断
- Turn 1 (`gemini-helium-low`, 新規セッション): `exp-00002`（`rmse_log_price: 0.151532`, `uploaded=false`, `sub-00002`）→ `submission_cap` で強制中断
- Review (`gemini-4-hydrogen-low`, 新規セッション) → `status: "complete"`, `accepted: 2`, `turns: 2`, `selected_submission_id: "sub-00002"`, MLflow 2 件 `COMMITTED`

### 再開・戦略・長期記憶の検証実績（`house-prices-advanced-regression-techniques`）

- `status --refresh`: 実 Kaggle CLI 2.2.6 から `team_count: 4324`, `top_lb_score: "0.00000"`, `num_allowed_submissions_now: 10` を取得（`Next Page Token` ヘッダ行・`No submissions found` を正常処理、`refresh_warnings: []`）。
- `plan --profile test`: 実 `agy`（`gemini-4-hydrogen-low`, `--sandbox`, `--json-schema`）から `evidence_refs: ["exp-00001"]` を含む構造化戦略計画を取得し `STRATEGY.md` / `state/latest_plan.json` を更新。
- `stop` → `resume`: `PAUSED` チェックポイント（Git `ff76cd7`）後に新規 HMA `fixed_k` 区間（`hma-2e3318da`）を開始し、`exp-00001` を重複実行せず `exp-00002`（`rmse_log_price: 0.151444`, MLflow `COMMITTED`, `git_commit: ff76cd7...`）へ継続、終了後 `PAUSED` チェックポイント（Git `3b6d4f6`）を保存。

### 提出監査・診断・レポートの検証実績

- `doctor --check-colab`: Python `3.12.16` / `git` / `uv` / `uvx` / `agy 1.6.4` / `Kaggle CLI 2.2.6` / `colab 0.8.0` / 書き込み権限 / `flame-chase` / 安全ポリシー（`auto_submit=False`, `test.allow_model_fallback=False`, `test.allow_gpu=False`, `prod.allow_unisolated_eval=False`） / Colab 残高（`199.99 CU`, `active_sessions=[]`）が `ok: true`。
- **隔離状態の正直な検出**: 現在の WSL2 には `bwrap` / 稼働中 `docker` がないため、`doctor` は `isolation: ok=false, level=restricted_env, strong=False` を明示表示します。`prod` プロファイルは `allow_unisolated_eval=False` のため、OS サンドボックス/コンテナなしでの本番ローカル評価を拒否します。
- **NVIDIA Kaggle 統合**: `config.toml` の `[research].nvidia_kaggle_path` を設定すると公式 MIT スクリプト（`fetch_competition_info`, `fetch_dataset_info`, `fetch_leaderboard_writeups`, `discussion_ingest/query`, `kernel_ingest/query`）を呼び出し、`untrusted: true` + 出典 URL + 取得日時付きで保存します。未設定時は `doctor` が `nvidia_kaggle: ok=false` を表示し、Kaggle CLI `topics` フォールバックを使用します。
- `submit`（`--approve` なし）: 実 `house-prices` の `sample_submission.csv`（1459 行）に対して厳密監査を通過し、SHA-256 付きで `status: "APPROVAL_REQUIRED", submitted: false` を返却（`submission.lock` 排他制御・`approved_sha256` 検証・`numAllowedNow` 不明時拒否・`max_submissions_per_session` 制限・MLflow/契約バージョン/成果物ハッシュ検証・通信断後の盲目再送防止を実装）。
- `report`: MLflow 正本・制御状態・提出履歴から日本語 Markdown レポートを生成。

### セキュリティ境界・予算制御・CV フィードバックの主要仕様

- **AI 起動予算（`budget.py` / `evaluation/gate.py`）**: `kaggle-agent run` 開始時から単一の `SessionBudgetTracker` を共有し、自動評価契約生成・Strategist・HMA ターン・知識整理をすべて合算管理します。`humanfia/flame-chase` の `_fixed_interrupt` には `max_turns` CLI 引数がないため、自作 `gate_launcher.py` が `_fixed_interrupt.evaluator.guarded_types` の `open_turn()` をラップし、永続化済みの `state/budget.json`（`active_session_invocations` / `active_session_invocation_limit`）を原子的に検査・課金します。上限超過時は HTTP `409`（`agent_invocation_budget_exceeded`）で新規ターンの開始自体を拒否し、不完全な NDJSON ログによる過剰な返金は行いません。
- **単調増加時計の共通 deadline（`budget.py` / `pipeline.py`）**: 実行全体で 1 つの `deadline_monotonic` / `exploration_deadline_monotonic`（最終化予約時間を確保）を共有し、初期化・自動契約・調査・戦略・Colab 確保・HMA 区間・実験全体（データ転送＋全 fold）・知識整理のすべてに残り時間を渡します。残り時間が不足する場合は新規処理を開始せず、`max(120.0, ...)` のような下限クランプは行いません。後処理（停止・GPU 解放）の超過時間は `postprocess_overrun_seconds` に別記録します。
- **Colab CU 監視と分離（`budget.py` / `adapters/colab.py`）**: 確保前残高チェックに加え、確保後に実測レート差分（`rate_after - base_rate_before`）を記録し、他ランタイムの消費レートと混同しないようにしています。各区間前に `checkpoint_vm_cu()` で途中経過を永続化・上限検査し、PC 突然停止後の残存 VM は次回 `reconcile` で `recover_orphan_vm_cu()` により推定消費分を回収します（厳密な課金上限の保証ではなく、保守的推定値と時間上限による安全ガードです）。
- **評価ゲート・Colab 隔離（`gate.py` / `isolation.py` / `adapters/colab.py`）**: 直接 `POST /submit` による未評価 OOF 投入を `403` で遮断し、`POST /evaluate` のみ受理します。ローカル実行は `bwrap` / `docker` が利用可能ならコンテナ隔離を使用し（Docker 時は `/work/...` パス・`PYTHONPATH=/work/src`・`[compute].docker_image` を整合）、未導入時は `restricted_env`（`strong_isolation=False`）として扱います。Colab では検証正解ラベルをローカル信頼側に保持し、fold ごとに学習行のみの `train.csv` と目的変数を除いた `valid_features.csv` をアップロード（`test.csv` のみハッシュキャッシュ）、実行後に fold ディレクトリを削除します。なお Colab も単一 VM ユーザー権限の制約があるため `colab_label_stripped_env`（`strong_isolation=False`）と分類し、`allow_unisolated_eval=False`（`prod` 既定）では明示許可なしでの実行を拒否します。
- **提出処理の fail-closed 化（`submission.py` / `cli.py`）**: 実提出（`--approve`）時は、MLflow 完了記録・`validation_version` 一致・`artifact_manifest.json` 存在・`oof.csv` / `test_preds.csv` 双方の SHA-256 一致・提出 CSV 形式監査・`--approved-sha256` の明示指定と一致・`numAllowedNow` 確認を**すべて必須**とし、欠損や不一致があれば拒否します。`max_submissions_per_session` は永続化台帳 `state/submissions.jsonl`（当日 UTC 提出分および `PENDING*` 全件）から直接集計するため、CLI 再起動で上限を回避できません。
- **CV フィードバック**: `flame-chase` の内部盲目台帳（`mle-submissions.jsonl` / `GET /scores` -> `403`）は維持しつつ、`POST /evaluate` 応答および `GET /feedback` で信頼側の `cv_score`, `fold_scores`, `fold_std`, `best_score_before`, `best_score_after`, `delta_from_best`, `improved`, `duration_seconds`, 失敗・重複理由を Researcher へ返却します。
- **NVIDIA Kaggle 実 CLI 準拠と `PUBLIC_INTEL.md`（`adapters/nvidia_kaggle.py`）**: 実リポジトリの `argparse` 仕様を確認し、`fetch_leaderboard_writeups.py <slug>`（`--limit` なし）、`discussion_ingest.py` / `kernel_ingest.py`（`--max-pages` / `--page-size`、`--limit` なし）、`*_query.py --limit`、`KAGGLE_API_TOKEN` チェックへ整合させました。取得内容を `workspace/research/PUBLIC_INTEL.md`（出典 URL・取得日時・`untrusted_external_data` 明記）に整理し、Strategist のコンテキストと Researcher プロンプトの両方に組み込みます。
- **リーダーボード・メダル境界分析（`leaderboard.py` / `adapters/kaggle.py`）**: Kaggle 公式の切り捨てルール（10 チーム未満は Gold 対象外 `None`）に従い、メダル対象コンペでは `leaderboard_scores_at_ranks()` で境界順位の実スコアを取得して現在スコアとの差を算出します。`submissions()` から最新/最高 Public LB を抽出し、`exp-xxxxx` が一致する同一候補のみ CV vs LB 差を計算します。フィールド単位の取得成否（`field_status`）を保持し、一部取得失敗時に古い値を最新扱いしません。
- **外側戦略ループ & セッション横断重複防止（`pipeline.py` / `evaluation/runner.py` / `adapters/tracking.py`）**: `run` / `resume` は `--max-segments` 未指定時に残予算内で複数区間を継続し、各区間終了ごとに `reconcile`・`STATUS.md` 更新・チェックポイント保存・停止要求および残予算確認を行います。学習開始前にコード内容・個別ファイルハッシュ・params・評価契約・データ/fold ハッシュ・backend から決定的な `fingerprint`（mtime 非依存）を計算して MLflow と照合し、同一完了済み実験の再学習を防ぎます（重複は `gate.rejected` として記録し有効回数に含めません。失敗/中断実験や `allow_duplicate=True` は再実行可）。
- **パイプライン全体停止 & 再現性 & 状態復元（`state.py` / `adapters/humanize.py` / `evaluation/runner.py`）**: `state/stop_request.json` を全ステージと `/turn/open` で確認し（次回新規 `run`/`resume` 開始時に自動クリア）、プロセス停止時は Linux `/proc/<pid>/stat` の開始時刻を照合して PID 再利用による誤停止を防ぎます。評価時はスナップショット化したスクリプトと決定的な `source_bundle.tar.gz`（mtime/uid/gid=0）を実行し、Colab 実行時は Colab 側の Python・ライブラリ・GPU 情報を `environment.json` に保存します。`restore_experiment_code()` で保存成果物から複数ファイルコードを復元・再評価できます。`reconcile` 時は現行 `validation_version` の完了実験が 0 件なら旧バージョンの最高スコアをクリアし、`test_preds.csv` のハッシュ整合性を確認します。
- **Colab 評価隔離と `allow_weak_colab_isolation`（`config.py` / `config.toml` / `pipeline.py` / `evaluation/runner.py`）**: ローカルのサンドボックス要件（`allow_unisolated_eval`）と Colab の弱い隔離許可（`allow_weak_colab_isolation`）を分離しました。Colab では検証正解ラベルをローカル信頼側に保持して fold ごとに目的変数除去済みデータのみ転送・終了後削除しますが、単一 VM ユーザー権限の制約があるため `strong_isolation=False` として記録します。`prod` プロファイルでは既定で `allow_weak_colab_isolation = false` のため、Colab 確保・HMA・AI 起動前に拒否されます。本番で Colab を利用する場合は `config.toml` の `[profiles.prod]` で `allow_weak_colab_isolation = true` を設定するか、`--allow-weak-colab-isolation` を明示指定してください（ローカル隔離要件は緩和されません）。
- **デフォルト時間配分と予算排他（`budget.py` / `state.py` / `cli.py`）**: `compute_time_budget()` に時間配分を集約し、`ユーザー指定/デフォルト` → `profile.max_duration_minutes 上限` → `finalize_reserve 調整（不足時は 20% 縮小）` の順で計算するため、既定 `config.toml` の `test` プロファイルでも探索時間（480s）が 0 になりません。`run` / `resume` は `run_lock` 取得後にのみ `budget.json` へセッションをバインドし、`budget.lock` 下の `update_budget_state()` と `expected_session_id` 照合により二重起動や古い `GateServer` による上書き・誤課金を防ぎます。
- **共通 deadline 伝搬と実験前 CU チェック（`evaluation/gate.py` / `adapters/colab.py`）**: `GateServer` は `min(max_experiment_minutes, exploration_deadline_epoch - now, turn_deadline_epoch - now)` を `LocalEvaluator` と `ColabAdapter`（`upload` / `download` / `ensure_data_synced` / `exec`）へ伝搬します。Colab 実行時は各実験前（ライブ `usage` 取得は 60s スロットル）および各 fold 境界で CU 予算を検査し、停止失敗時は `owned_vm_*` を消去せず保持して次回起動時の新規 GPU 確保をブロックします（残存 VM の CU 回収は `owned_vm_last_accounted_at` を進めて二重計上を防止）。
- **契約バージョン保護とゲート受理状態の区別（`evaluation/contract.py` / `evaluation/gate.py`）**: 同一内容の契約再生成は version を維持し、異なる条件での同 version 上書きは拒否（`version=None` または `auto_bump_version=True` で自動インクリメント）します。`GateServer` は MLflow に `kaggle_agent.gate_status`（`accepted` / `rejected`）と拒否理由タグを記録し、重複・失敗・中断実験を有効実験数から明確に分離します。
- **次回 E2E テスト手順（ユーザー承認後に軽量モデルで実施・練習コンペ `house-prices-advanced-regression-techniques` 想定）**:
  1. デフォルト `config.toml` で `kaggle-agent doctor --flame-chase <path> --check-colab` を確認
  2. `kaggle-agent run house-prices-advanced-regression-techniques --profile test --compute cpu --k 1 --flame-chase <path>`（自動契約・公開情報収集・軽量モデル HMA・CV フィードバック・MLflow 保存）
  3. 途中 `kaggle-agent stop` → `kaggle-agent resume`（状態復元・重複実験防止・継続探索）
  4. `kaggle-agent submit house-prices-advanced-regression-techniques`（監査ドライラン確認、実提出なし）および Colab VM 解放確認（`Active assignments: 0`）
- **検証済み範囲と制約**: 今回の最終バグ修正では実 AI 起動 **0 回**・Colab GPU 確保 **0 回**・Kaggle 実提出 **0 回**。正式対応環境は WSL2 / Linux です。`humanfia/flame-chase` には `max_turns` パラメータがないため `GateServer` の `open_turn` ラップで制御（進行中ターン内の細かなトークン消費までは非制御）。Colab の単一 VM ユーザー制約・CU 推定値の非厳密性・PC 突然停止時の即時 VM 解放不可・`/proc/<pid>/stat` の Linux 限定は許容された既知制約です。`hmz==0.4.5`、`flame-chase` は `37ba49f0257919e535c05675b1390878e7a1c6b9` 基準。

## 次のステップ

- 必要に応じて WSL2 へ `bwrap`（または Docker Desktop 起動）、`KAGGLE_API_TOKEN`、`NVIDIA/nvidia-kaggle` チェックアウトを配置し、実環境での統合検証（隔離実行・`NVIDIA` 調査・実 `run <slug>` 自動評価契約・複数区間ループ・実 Colab VM での per-fold 隔離と CU 監視）を実施する。
- 上記の実環境確認後、Phase 5（練習コンペおよび規約適合の開催中メダル対象コンペでの同一予算比較評価）へ進む。
