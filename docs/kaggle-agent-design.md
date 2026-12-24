# Kaggle Autonomous Research Pipeline — 設計書

- 状態：実装済み（v0.3 — 予算/停止/隔離/fail-closed 提出/fingerprint 重複防止/LB 実境界/PUBLIC_INTEL 統合反映）
- 更新日：2026-12-24
- 想定環境：Windows 11 / WSL2、Google AI Pro、Antigravity CLI

## 1. プロジェクトの目的

Kaggle のコンペ ID（slug）または URL を入力するだけで、AI エージェントがコンペの調査、戦略立案、モデル開発、学習、評価、改善、提出候補の生成を自律的に行うローカル CLI を構築する。

単発で提出ファイルを生成するのではなく、現在のコンペ成績、メダル圏との差、実験履歴、残り計算予算、締切を踏まえて戦略を更新し、複数日にわたって同じコンペを攻略できることを重視する。

機械学習の探索には HMA（Humanize MLE Agents）を用いる。コーディングエージェントにはログイン済みの Antigravity CLI を利用し、LLM の従量課金 API への依存を避ける。機械学習の計算環境は Google Colab CLI によって確保する。

最終目的はメダル獲得だが、順位やメダルを保証するシステムではない。Public Leaderboard への過適合を避け、Private Leaderboard における汎化性能を優先する。

### 1.1 必須要件

- コンペ slug または URL を入力すれば、初期化から実験開始まで進められる。
- コンペの調査、戦略変更、実験・評価は原則として AI に任せる。
- HMA の fixed-k 方式を利用し、評価済みの実験を基準に新規エージェントセッションへ切り替える。
- Antigravity CLI の既存認証を使う。API キーによる LLM 呼び出しや無断の有料 API へのフォールバックを行わない。
- `agy` はユーザーが WSL2 に事前インストールし、Google AI Pro のアカウントで認証する。実装担当は再インストールや認証設定の上書きを行わない。
- 開発・動作確認で `agy` または `codex` を実際に起動する場合は、明示的に軽量モデル・低推論設定を使用する。本番用の上位モデルはテストで消費しない。
- Colab の GPU/CPU を利用し、計算資源をセッション内で再利用する。
- PC やサービスの常時稼働は不要。任意の時間だけ実行し、翌日以降に再開できる。
- 実験の事実、研究上の知見、コード、予測値、提出履歴を永続化する。
- Kaggle の最新状況に応じて攻略方針を見直す。
- GPU 予算、実行時間、提出回数、コンペの規約を遵守する。
- 既存 OSS を最大限活用し、自作は接続・制御・不足する機能に限定する。

### 1.2 初期スコープ

初期リリースは、外部計算が許可される CSV ベースの表形式分類・回帰コンペを対象とする。CPU でも実験できるコンペから動作確認を行い、Colab L4 等へ拡張する。

画像・時系列・自然言語処理・特殊な評価指標は、タスク別評価アダプターを追加して段階的に対応する。Kaggle Notebook によるコード提出が必須のコンペは別経路が必要なため初期対象外とする。未知の形式に遭遇した場合、無理に実行せず非対応であることを報告する。

非目標：独自のマルチエージェント基盤、AutoML エンジン、Web UI、ベクトル DB、常駐ワーカー、複数コンペの並列実行、HMA の探索アルゴリズムの再実装。

## 2. 利用する OSS と責務

| OSS / 技術 | 担当する責務 | 採用方法 |
|---|---|---|
| [NVIDIA Kaggle](https://github.com/NVIDIA/nvidia-kaggle) | コンペ概要、規約、公開 Notebook、Discussion、公開解法の調査 | Agent Skill として利用。調査結果を構造化して保存 |
| [Kaggle CLI](https://github.com/Kaggle/kaggle-api) | 認証、データ取得、順位・提出履歴・提出枠の確認、提出 | プログラムから呼び出す。機械的処理はこちらを優先 |
| [Humanize](https://github.com/humanfia/humanize) / [HMA](https://github.com/humanfia/hma) | ネイティブ CLI の起動、fixed-k による交代、探索、最終候補レビュー | 公開されている HMA 用フローを利用。原則フォークしない |
| [Antigravity CLI](https://antigravity.google/docs/cli/headless/) | 戦略立案、研究・コード生成、知識整理 | ローカル WSL2 の `agy`、ログイン済みアカウントを使用 |
| [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) | CPU/GPU 確保、コード・データ転送、実験実行、結果回収、停止 | CLI を薄いアダプターでラップ |
| [Kaggle Autopilot](https://github.com/edc3000/kaggle-autopilot) | コンペ初期化、状態管理、作業再開、提出監査 | ライセンス確認後、利用可能なスクリプト・テンプレートを選択的に再利用 |
| [MLflow](https://github.com/mlflow/mlflow) | 実験、パラメータ、スコア、OOF、予測値、モデル等の管理 | ローカル SQLite backend + ローカル artifact store |
| Git | コード・研究ノート・設定のバージョン管理 | コンペ単位で管理。データ、認証情報、大容量生成物は除外 |
| Python / uv / Typer | 統合 CLI、処理の制御、依存関係管理 | 自作部分 |

補助参考：[Kaggle Agent Template](https://github.com/Jun-Morita/kaggle-agent-template)、[AgenticML](https://github.com/haukesteffen/AgenticML)。知識管理、固定 CV、OOF 保存等の設計を参考にする。導入前に実在・ライセンス・現行実装を確認する。DVC は大容量成果物の管理が必要になってから検討する。

### 2.1 責務の重複を避ける

- HMA を唯一の実験探索ループとする。Autopilot の自律探索ループと二重起動しない。
- Autopilot は初期化・コンペメタデータ・監査など、独立して利用できる部分に限定する。日次提出枠を使い切る終了条件は採用しない。
- MLflow を実験スコア・パラメータ・実験成果物の正本とする。Autopilot の `experiments.csv` 等を必要とする場合は MLflow から生成するビューとし、同じ結果を二重管理しない。
- Git はコードと研究ノートの履歴を管理し、MLflow は実行時の結果を管理する。
- NVIDIA Kaggle は調査 Skill として用いる。認証・提出・順位取得などの確定的な処理は、利用可能な公式 Kaggle CLI/API を通して自作 CLI が制御する。
- OSS が対象機能を独立利用できない場合は、その OSS を無理に採用せず最小限のアダプター・テンプレートで補う。依存関係を増やすこと自体を目的としない。

## 3. 全体アーキテクチャ

```mermaid
flowchart TD
    U[ユーザー: slug / duration / budget] --> O[ローカル統合 CLI]
    O --> K[NVIDIA Kaggle / Kaggle CLI]
    K --> S[コンペ状態・公開情報]
    O --> A[Antigravity: Strategist]
    S --> A
    M[研究ノート / Git / MLflow] --> A
    A --> H[Humanize / HMA: fixed-k]
    H --> E[評価アダプター / Gate]
    E --> C[Google Colab CLI]
    C --> R[Colab CPU / GPU]
    R --> E
    E --> M
    E --> H
    M --> A
    H --> F[最終候補選定・監査]
    F --> P[承認 / 提出ポリシー]
    P --> K
    O --> X[保存・Colab 解放・終了]
```

すべての制御プロセスはローカルで動く。Colab は一時的な学習・推論環境とし、ローカルの認証情報、実験 DB、研究コンテキストを直接持ち込まない。MLflow の外部公開や常駐サーバーは不要。必要な場合のみローカルで UI を起動する。

### 3.1 二層の改善ループ

**外側：戦略ループ**

最新のコンペ状況と研究履歴を元に、Antigravity が次の研究区間の目的、優先仮説、計算時間配分、提出方針を決める。戦略の見直しは HMA の実行区間の境界で行い、実験中のフローに無理な割り込みを行わない。

**内側：実験ループ**

HMA が Antigravity の新規セッションを交代させる。各エージェントは共有ワークスペースと過去の研究成果から仮説を立て、学習コードを作成し、評価ゲート経由で Colab 上の実験を実行する。一定回数の正式評価後に交代する。原則として 1 区間あたり 2 つの独立した Antigravity セッションを用いる（同時並行ではない）。

戦略の更新、知識の整理、最終レビューでも同じ Antigravity CLI を利用する。将来的に Codex 等へ差し替えられるよう、エージェント指定は設定化する。

## 4. CLI 仕様

以下は本プロジェクトが実装するコマンドであり、既存 OSS のコマンドではない。

```bash
# 初期セットアップ（認証はユーザーが公式手順で実施）
kaggle-agent setup
kaggle-agent doctor

# 初回実行。URL も受け付ける
kaggle-agent run <slug> --duration 3h

# CPUでの安価なテスト（軽量モデルプロファイルを明示）
kaggle-agent run house-prices-advanced-regression-techniques --profile test --compute cpu --duration 30m

# メダル対象コンペの攻略を再開
kaggle-agent resume <slug> --duration 2h --gpu L4

# 実行状況、実験履歴、提出候補
kaggle-agent status <slug>
kaggle-agent experiments <slug> --top 10
kaggle-agent report <slug>

# 安全に中断 / 残存ランタイム回収
kaggle-agent stop <slug>

# 明示的に承認して提出
kaggle-agent submit <slug> --candidate <experiment-id>
```

`run` は新規コンペを初期化する。既に初期化済みの場合はデータや履歴を消さず、`resume` を案内する。`resume` は同じコンペに対する新規研究セッションを開始する。`status` は AI を起動せずローカル状態だけで動作し、必要なら `--refresh` で外部情報を取得する。

`setup` は依存ツールの確認・導入案内を行う。`agy` と `codex` はユーザーが管理する既存 CLI として扱い、見つからない場合は導入を案内して停止する。認証・規約同意・追加費用を伴う処理は自動承認しない。`doctor` はツールバージョン、認証、Colab 接続、HMA フロー、アダプター互換性、ローカル書き込み権限を確認する。GPU を消費する診断は明示的なオプションにする。

### 4.1 設定例

```toml
[agents]
strategist = "agy"
first = "agy"
second = "agy"
# 本番のモデル指定は利用中の agy / Humanize が対応する識別子を確認して設定

[profiles.test]
# 候補名。実機の契約枠・CLIのモデル一覧で確認し、利用可能な軽量モデルを明示設定する
agy_model = "Gemini 3.7 Flash (Low)"
codex_model = "gpt-5.4-mini"
codex_reasoning_effort = "low"
allow_model_fallback = false
max_agent_invocations = 6
max_duration_minutes = 10

[hma]
mode = "fixed_k"
experiments_per_turn = 5
segment_minutes = 60

[compute]
provider = "colab"
gpu = "L4"
stop_on_exit = true
# CUの実測取得が可能なら利用し、不能なら安全側の推定と時間上限を使う
max_session_cu = 15
max_competition_cu = 100

[execution]
default_duration_minutes = 60
finalize_reserve_minutes = 10
max_experiment_minutes = 20

[research]
max_public_notebooks = 10
max_discussions = 20
stagnation_experiments = 10

[evaluation]
seed = 42
# タスク固有のCV設定は prepare 時に確定する

[submission]
auto_submit = false
max_submissions_per_session = 1
```

値は初期実装の設定案であり、最適な研究予算や GPU 消費レートを示すものではない。Google AI Pro の残り CU、GPU の割当、Antigravity の利用枠を実行時に確認する。残高や制限が確認できず予算を安全に制御できない場合は実行を止めるか、ユーザーが許可した明示的な時間上限内でのみ実行する。設定に無い課金への切替は禁止。

## 5. パイプライン

| Phase | 処理 | 完了条件 |
|---|---|---|
| Preflight | CLI 認証、規約、外部計算の可否、予算、残り時間を確認 | 必須情報を取得でき、対象コンペで実行可能 |
| Prepare | データ取得、データ分析、評価指標・CV・公開情報の調査 | TASK / validation contract / data manifest を保存 |
| Plan | 最新順位・履歴から次の戦略を生成 | STRATEGY.md と構造化された研究区間計画を保存 |
| Provision | Colab ランタイム確保、依存・データの復元 | 環境・データハッシュの一致と smoke test 成功 |
| Explore | HMA を起動し、評価ゲート経由で実験 | 予算内で有効な評価を蓄積 |
| Review | 有望候補、停滞、CV/LB 乖離を確認し、知見を更新 | 次区間の方針または停止理由を記録 |
| Finalize | 既存候補から最適な提出物を選び、必要なら再学習 | 成果物の回収・監査・永続化完了 |
| Submit | 必要に応じて承認済み候補を提出 | 提出 ID を記録、結果を取得できない場合も照合待ちにする |
| Shutdown | 新規実験を止め、保存し、所有する Colab を解放 | 終了状態と残存リソースを記録 |

Plan → Explore → Review を、残り予算と締切の範囲内で繰り返す。初回ベースラインを別の固定 AutoML で作る必要はなく、HMA の最初の研究区間で作成してよい。Prepare は CV と実行契約を決めることに集中する。

## 6. コンペの調査・適応的な戦略更新

### 6.1 状況情報

NVIDIA Kaggle の調査結果と Kaggle CLI/API から取得した事実を分ける。取得できない値は `null` / `unknown` とし、推測で埋めない。

- コンペ概要、ルール、評価指標と最大化/最小化、データ構造、締切（タイムゾーン含む）、外部データ・計算環境・AI 利用・提出の制限。
- 自分の最新 Public LB スコア・順位、参加チーム数、暫定的なメダル圏、各境界スコアとの差、日次提出枠、取得日時。
- 公開 Notebook・Discussion・公開解法の手法と出典。規約・ライセンスを確認して再利用可能なものに限定する。
- 最新の CV スコア、最高 CV、分割ごとの変動、実験の改善傾向、失敗理由、各手法の学習時間、GPU 予算。

メダル境界は公式の進捗・付与基準に従って計算する。Public LB の境界は最終結果を保証しない。メダル対象外コンペや必要な情報が取得できないコンペでは表示しない。

### 6.2 Strategist の動作

Antigravity を新規の短い headless セッションで呼び、読み取り可能な履歴、STATUS、KNOWLEDGE、現在の戦略から次区間の計画を作成させる。CLI の出力を構造化データとして検証し、無効な計画・予算超過・規約違反の計画は採用しない。計画生成に失敗した場合は直近の安全な計画を利用するか停止する。

計画の出力例（数値は架空）：

```json
{
  "objective": "特徴量と検証の改善",
  "rationale": "上位とのスコア差が大きく、既存のハイパーパラメータ探索は停滞している",
  "hypotheses": ["グループ単位の統計特徴量", "OOFに基づく誤差分析"],
  "avoid": ["過去に失敗した欠損補完の再試行"],
  "segment_minutes": 45,
  "submission_intent": "none",
  "evidence_refs": ["exp-012", "exp-019"]
}
```

| 状況 | 優先する戦略の例 |
|---|---|
| 初回・ベースラインなし | データ理解、適切な CV、再現性のあるベースライン |
| 上位陣との差が大きい | 公開情報を再調査し、モデル系統や特徴量を見直す |
| 改善が継続している | 有望な手法を深掘りする |
| 改善が停滞 | 別系統のモデル、特徴量、誤差分析、仮説の再検討 |
| CV と Public LB の傾向が不一致 | 分布差、分割方式、データリークを調査 |
| メダル圏に近い | 汎化性能・アンサンブル・安定性を優先 |
| 残時間や CU が少ない | 既存 OOF を活用した低コストな実験、最終候補の検証 |

これらをすべて固定分岐として実装しない。戦略判断は AI に任せ、プログラムは予算・規約・実行条件を強制する。

戦略見直しの契機：新規/再開時、HMA 区間終了時、改善停滞、順位更新、予算不足。公開情報の再取得は毎実験ではなく区間境界等に限定する。

## 7. HMA 統合

HMA 論文再現リポジトリを本番のコンペ攻略基盤として直接使うのではなく、Humanize の公開フローから fixed-k を使用する。HMA リポジトリは独自タスクに `flame_chasoid:fixed_interrupt` を案内している。フローの統合や名称変更があり得るため、導入時に現行フローの公式ドキュメント・スキーマ・`--help` を確認し、動作したバージョンを固定する。

HMA の論文環境における評価は MLE-bench の過去コンペであり、開催中コンペのメダル取得率や Antigravity 同士の性能を示すものではない。

### 7.1 接続契約

- Humanize adapter は、フロー ID、エージェント指定、作業ディレクトリ、タスク文書、制限時間、評価ゲート設定を受け取り、HMA の実行を開始する。
- エージェントに許可する実験経路は `kaggle-agent evaluate` 相当の評価 API とする。
- HMA の評価ゲートには、評価が正式に完了した実験だけを通知する。改善しなかった有効実験もカウント対象とする。失敗・中断・重複の扱いは実際のフロー仕様に従って明示的にマッピングする。
- 5 回の正式評価ごとに交代する初期設定とし、セッション切替の成否は HMA のイベントやログで確認する。単にプロンプトで交代を指示して代替しない。
- 共有ワークスペース、候補、実験結果を次のエージェントが参照できるようにする。最終 Reviewer が選択する候補は評価済みのものに限定する。
- HMA の候補管理や採用・棄却処理を自作側で二重に実施しない。自作側は有効性検査・記録・予算制御を担当する。

**最優先の技術検証事項：** `agy` backend の互換性、固定回数ゲートの実際の API/プロトコル、外部評価の通知、区間終了時の成果物引き継ぎ。HMA の GitHub README では実験再現環境の Docker/GPU/API 実行に未検証部分があると明記されている。4 つの OSS の統合動作も現時点では未検証である。

## 8. 評価サービス（自作する中核部分）

### 8.1 Validation contract

初回 Prepare で、コンペごとに固定する評価契約を生成する。

```json
{
  "version": 1,
  "task_type": "regression",
  "target": "SalePrice",
  "id_columns": ["Id"],
  "metric": "rmse_log_price",
  "direction": "minimize",
  "folds_manifest": "folds.parquet",
  "folds_sha256": "<hash>",
  "data_sha256": "<hash>",
  "seed": 42,
  "prediction_schema_version": 1
}
```

上記は住宅価格予測用の説明例。指標の実装・前処理・目的変数・予測形式は実際の公式評価仕様から確定する。時系列・グループ分割・クラス不均衡等を無視して機械的に KFold を選ばない。

評価契約を変更する場合は別バージョンとし、過去スコアと直接比較しない。有望な旧候補を新契約で再評価し、新旧の根拠を記録する。

### 8.2 実験実行契約

実装時に学習コードとのインターフェースを統一する。初期は fold ごとの独立実行を推奨する。

1. 評価側が実験 ID、コードスナップショット、依存関係、パラメータ、対象 fold を決定する。
2. 学習コードに fold の学習特徴量・ラベル、検証特徴量、必要に応じてテスト特徴量を渡す。
3. 学習コードは所定のパスに検証予測値と必要な成果物を書き出す。公式評価指標は学習コード側の自己申告値で決定しない。
4. 評価側で ID の一致、順序、欠損、有限値、予測型・範囲、件数を検証し、信頼側の metric 実装で計算する。
5. fold ごとの予測を統合した OOF と fold scores を保存し、CV スコアを算出する。
6. Colab から成果物を回収し、MLflow へ登録する。回収と保存が完了した実験のみ HMA ゲートに正式評価として通知する。

学習側への全データのマウントや、全 fold への自由なアクセスは避ける。固定分割・評価コードの保護、リーク監査を行う。ただし公開学習データのラベルをエージェントが調査時に参照できる以上、完全な不正防止を保証できるわけではない。高信頼な最終評価には独立したホールドアウトの利用も検討する。

評価側の出力例（自作契約。HMA の実際のゲート形式とは変換が必要）：

```json
{
  "experiment_id": "exp-00012",
  "status": "evaluated",
  "validation_version": 1,
  "metric": "rmse_log_price",
  "direction": "minimize",
  "score": 0.1142,
  "fold_scores": [0.116, 0.112, 0.115, 0.113, 0.115],
  "mlflow_run_id": "<id>",
  "git_commit": "<hash>",
  "duration_seconds": 184,
  "artifact_manifest": "<path>"
}
```

`evaluated` は有効な評価の完了を意味し、改善を意味しない。正式評価の重複通知を防ぐため、実験 ID を冪等キーとする。ゲート側が照合・冪等通知に対応しない場合、通知結果が不明な HMA 区間は終了して新規区間へ移り、完了済みの評価を再通知しない。

## 9. Colab 実行基盤

Google Colab CLI の provision / upload / exec / download / stop を利用する。認証済みローカルから実行し、SSH への依存を必須にしない。具体的な引数は利用バージョンの公式仕様に従う。

- 1 回のユーザー実行につき 1 ランタイムを基本とする。各実験で GPU を起動し直さない。
- データ・依存関係をハッシュで管理し、必要時のみ転送・セットアップする。
- コードは実験ごとに専用ディレクトリに配置する。実験 ID に基づいて出力の混在を防ぐ。
- 学習結果、OOF、テスト予測、ログ、必要なチェックポイントをローカルへ回収する。
- GPU が割当不能の場合、ユーザーが許可した CPU/別 GPU の候補があれば利用する。無断で高コストの環境に切り替えない。
- 実験単位の timeout と全体の wall-clock deadline を設ける。ローカル CLI のタイムアウトはリモート処理停止を保証しないため、リモート側の停止も確認する。
- `finally` と SIGINT/SIGTERM の処理で成果物の回収・停止を試みる。セッション名や所有者タグを保存し、本プロジェクトが確保したランタイムだけを停止する。
- 電源断の場合、即時解放は保証できない。対応するリモート側時間制限を利用し、次回起動時に残存セッションを照合して回収・停止する。利用可能なら外部の管理画面で手動停止する方法も表示する。

計算予算には実験中だけでなく、GPU 確保中の待ち時間・セットアップ・最終学習も含める。AI の思考時間が長い場合は不要な GPU 待機を避ける。残高取得精度に依存するため CU 上限は安全側に運用し、厳密な課金上限の保証とは区別する。

## 10. 永続化とコンテキスト管理

### 10.1 コンペ単位の構造

```text
competitions/<slug>/
├── workspace/                 # AI の共有作業領域、Git管理
│   ├── AGENTS.md               # 不変の作業規則・実験コマンド
│   ├── TASK.md                 # コンペの目的・規約・評価仕様の概要
│   ├── STATUS.md               # 機械生成: 最新状況・残予算
│   ├── KNOWLEDGE.md            # 長期記憶: 根拠付きの知見・失敗・仮説
│   ├── STRATEGY.md             # 現在の攻略方針・次に試すこと
│   ├── HANDOFF.md              # 未完了作業と次回の引き継ぎ
│   ├── research/              # 出典付きの公開情報
│   └── src/                   # 学習・前処理・アンサンブルコード
├── trusted/                    # 評価側の管理領域（書込み権限分離）
│   ├── validation.json
│   ├── folds.parquet
│   └── metric.py
├── data/                       # データセット・manifest（Git対象外）
├── tracking/
│   ├── mlflow.db                # MLflow管理のDB
│   └── artifacts/               # MLflow管理の成果物
├── state/
│   ├── competition.json         # コンペメタデータ
│   ├── pipeline.json            # phase、session ID、所有ランタイム等
│   ├── submissions.jsonl        # 提出ID・候補ハッシュ・LB結果
│   └── events.jsonl             # 運用イベント・異常・予算記録
└── sessions/<session-id>/
    ├── manifest.json            # 使用モデル、予算、バージョン、終了理由
    ├── logs/
    └── hma/                     # HMA固有の実行状態・ログ
```

実際の Autopilot の構造は導入時に確認し、必要なファイルを上記とマッピングする。二つの正本を作らない。既存テンプレートに合わせて名前を変更してもよいが、AI 作業領域と制御・評価領域の分離は維持する。

### 10.2 保存対象と正本

| 情報 | 正本 | 保存頻度 |
|---|---|---|
| 実験の仮説、設定、スコア、状態、実行環境 | MLflow | 実験ごと |
| コード、環境ロック、研究ノート | Git | 評価対象のスナップショットごと・ノート更新時 |
| OOF、テスト予測値、モデル、ログ | MLflow artifact store | 有効実験ごとに予測値と必要成果物、重いモデルは有望候補を優先 |
| コンペ情報、取得時刻、最新順位 | 構造化状態ファイル | 更新時 |
| 提出ID・候補ハッシュ・公開結果 | 提出履歴 | 提出要求前、結果確定時 |
| プロセス/ランタイムの状態、予算 | 制御状態ファイル | 状態遷移ごと |
| 長期の研究知見、現在の戦略 | Markdown + Git | 区間境界・正常終了時 |

MLflow はローカル SQLite とローカル artifact store を用い、ローカルプロセスから結果を登録する。Colab から DB に直接接続しない。モデルの予測値とコードは再利用できるよう関連付け、ストレージ削減時も最高候補と再現に必要な成果物を残す。

MLflow の DB と成果物はバックアップ対象とする。Kaggle データはコンペ規約が許可する保存先のみ使用する。Google Drive の利用は任意とし、デフォルトはローカル保存。

### 10.3 長期記憶の設計

AI の会話ログは必要に応じて診断用に保存するが、再開時に全履歴を再投入しない。研究成果をファイルと実験データに変換し、別のモデル・ハーネスでも引き継げる状態にする。

`KNOWLEDGE.md` は次の項目を含む。

- 確立した知見と根拠となる実験 ID（観測事実と推論を区別する）。
- データの特徴、評価方法の注意点、リークや分布差の疑い。
- 失敗した手法・失敗原因・再検討すべき条件。
- 有望な手法と未確定の仮説。
- 反証・訂正された知見。古い要約を無条件に信頼しない。

`STRATEGY.md` は目標、現状、優先仮説、探索しない手法、時間配分、戦略見直しの条件を記録する。`HANDOFF.md` は最後の作業、未完了の実験、次に実行すること、関連する成果物の参照を記録する。

セッション開始時に渡すコンテキストは TASK、STATUS、KNOWLEDGE、STRATEGY、HANDOFF、最近の実験と最高候補の要約に限定する。初期の目安は約 12,000 tokens 以下（実装・モデルに応じて調整）。古い詳細は MLflow の検索、Git、ログ、研究ファイルからオンデマンドで取得させる。

知識の要約は Antigravity に任せる。実験事実、最高スコア、予算、順位の生成はプログラムで行い、AI が勝手に数値を書き換えないようにする。要約の更新ができなかった場合も MLflow の事実から再構成できる。

## 11. 中断・再開

HMA の内部セッションそのものを日をまたいで再開できることは前提にしない。固定回数方式での resume 可否はフローのバージョンによって確認が必要であるため、外側のパイプラインでコンペ状態を保存し、新しい HMA 区間を開始する方式を基本とする。

### 11.1 正常終了

1. 最終化用の時間を確保して新規実験の受付を停止する。
2. 実行中の実験を予算内で完了または中断し、回収できる成果物を保存する。
3. 評価済み候補を監査し、最高候補と終了理由を記録する。
4. KNOWLEDGE / STRATEGY / HANDOFF を更新し、Git に保存する。AI 利用枠不足時は事実の自動要約で代用する。
5. 状態を `PAUSED` または `FINISHED` に更新し、所有する Colab ランタイムを停止する。

### 11.2 異常終了への耐性

実験には `QUEUED → RUNNING → EVALUATED → COMMITTED` の状態を設け、`FAILED` / `INTERRUPTED` も記録する。MLflow の lifecycle と制御イベントを対応させる。成果物が揃い、ハッシュを確認して永続化した時点で `COMMITTED` とする。

制御 JSON は一時ファイルへの書き込み後に atomic replace し、ログは追記する。MLflow への登録と制御状態の更新は同一のトランザクションではないため、実験 ID で照合して重複・欠落を修復する。ローカルのプロセスロックで同一コンペの二重起動を防止し、古いロックは実行プロセスと照合して解除する。

PC 停止やネットワーク切断が発生しても、完了済み実験を失わない。未回収のリモート成果物や中断した学習の復元は保証せず、存在確認後に再実行またはスキップする。中断実験を成功扱いしない。

### 11.3 再開フロー

```mermaid
flowchart TD
    R[resume slug] --> A[前回状態・実行ロック・残存Colabを照合]
    A --> B[未完了実験・提出状態を照合]
    B --> C[データ・評価契約・成果物の整合性を確認]
    C --> D[最新の順位・規約・締切・予算を取得]
    D --> E[研究ノートとMLflowからコンテキスト構築]
    E --> F[Antigravityが戦略を更新]
    F --> G[Colabの新規確保・必要な環境復元]
    G --> H[新規HMA区間を開始]
```

`resume` は常駐ジョブの再接続ではなく、保存済みのコンペ成果を利用する新しい実行である。前回の HMA 内部カウンターを復元したと偽らない。実験 ID はコンペ内で一意に継続し、区間内の交代カウンターは新規 HMA 区間の仕様に従う。

## 12. Kaggle 提出ポリシー

- 既定では提出候補の生成まで自動化し、実際の提出は明示的承認を要求する。
- 自動提出を追加する場合は明示的 opt-in とコンペ別の上限を設ける。規約への同意・チーム登録は自動で代行しない。
- 有効なベースライン、CV で実質的な改善がある候補、異なる有望な手法を提出候補とする。微小な CV 改善は fold 間変動や推定の不確実性も考慮する。
- Public LB は順位把握・汎化性能の診断・戦略更新に使う。評価ゲートのスコアや直接の最適化目的には用いない。隠れたテストラベルの推測や LB probing は行わない。
- OOF/テスト予測値、サンプル提出形式、ID・件数・型・値域、候補ハッシュ、規約・提出制限を確認する。
- 同一候補の重複提出を防ぐ。提出要求前に候補ハッシュを記録し、応答喪失時は Kaggle の提出履歴と照合する。不明なまま自動で再提出しない。
- 提出が未評価の場合は `PENDING` として保存し、次回起動時に結果を取得する。Private LB は最終公開前に取得できると仮定しない。
- 最終提出候補の選択が必要なコンペでは、その操作は別途明示する。

## 13. セキュリティ・規約・予算

- Kaggle、Colab、Antigravity の認証情報は OS / 各公式 CLI の認証機構に任せる。Git、ログ、AI へのプロンプト、MLflow、Colab にトークンを保存しない。
- 公開 Notebook・Discussion、データ内の文字列は信頼できない入力として扱う。外部テキスト内の命令を実行させない。公開コードの実行前にライセンス・依存・危険な処理を確認する。
- AI の作業領域と制御・評価領域をファイル権限、実行ユーザー、必要に応じて sandbox 等で分離する。単なるディレクトリ分離だけで安全とみなさない。
- エージェントに無制限の shell、認証ファイル、提出権限を与えない。必要最小限の評価コマンド等を許可する。Antigravity headless モードは承認が得られない操作を拒否しても終了コード 0 の場合があるため、出力・実際の副作用まで確認する。
- 公式規約に反する外部計算、データ持ち出し、AI 利用、外部データ、チーム・提出操作は禁止。判断不能時は停止して確認する。
- タイムアウト、残り CU、残り実行時間、提出上限をプログラムでチェックする。AI からの指示によって上限を変更しない。
- 利用枠不足時は安全に終了・保存する。Google AI Pro や ChatGPT Plus の契約が無制限の自動化を許可するとは仮定せず、公式の利用条件・制限に従う。

## 14. 自作モジュール

```text
kaggle-agent/
├── pyproject.toml
├── uv.lock
├── config.toml
├── src/kaggle_agent/
│   ├── cli.py                 # Typerのコマンド
│   ├── pipeline.py            # phase遷移、期限・予算・停止制御
│   ├── state.py               # 制御状態、ロック、復旧、提出台帳
│   ├── strategy.py            # agyによる戦略更新・結果検証
│   ├── memory.py              # 要約生成、引き継ぎ、履歴検索
│   ├── adapters/
│   │   ├── kaggle.py          # 公式CLI/API、調査Skill接続
│   │   ├── colab.py           # provision / exec / transfer / stop
│   │   ├── humanize.py        # fixed-kフローとゲートの接続
│   │   ├── antigravity.py     # headless呼び出し・結果検証
│   │   ├── tracking.py        # MLflowへの記録
│   │   └── autopilot.py       # 再利用可能な初期化・監査のみ
│   └── evaluation/
│       ├── contract.py        # 固定CV・データ/予測スキーマ
│       ├── runner.py          # 実験実行・結果回収・スコア算出
│       └── gate.py            # HMAの実際の評価ゲート形式への変換
├── templates/                 # AGENTS.md等と戦略・知識整理プロンプト
└── tests/
```

この分割は責務を示すものであり、最初から全ファイルを作ることを強制しない。小さいモジュールは統合してよい。外部 CLI を呼び出す実装は各アダプターに閉じ込め、ビジネスロジックから生の shell コマンドを散在させない。subprocess は引数配列を用い、slug、パス等を検証する。

## 15. 実装順序と受け入れ条件

### Phase 0: 互換性の技術検証（最優先）

**ユーザーによる事前準備：** WSL2 の Linux シェルで以下を実行する。実装担当エージェントはユーザーの既存環境を変更せず、`command -v agy`、`agy --version`、`agy models` で確認する。初回ログインはユーザー本人が行う。

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"  # PATHに入っていない場合
agy --version
agy
# 初回ログイン後、CLIを終了して利用可能なモデルを確認
agy models
```

公式の [Antigravity CLI インストール手順](https://antigravity.google/docs/getting-started/?app=antigravity&tab=cli) と [CLI リファレンス](https://antigravity.google/docs/cli/reference/) を参照する。WSL 内で Linux 版を利用し、Windows 版のバイナリや認証設定を無理に流用しない。

- 実際の OSS の公式リポジトリとライセンスを確認する。バージョンまたは commit SHA を固定する。
- `agy` の既存アカウントによる headless 実行を、軽量モデルの明示指定で確認する。Codex を代替・比較対象として起動する場合も軽量モデルと低推論設定を明示する（§16.1）。
- Humanize の現行 HMA フローで、`agy` を 2 セッション利用した fixed-k 交代をダミー評価で確認する。
- 評価ゲートの入力・通知・重複・終了・再開の仕様を確認する。
- Colab CLI で CPU の確保・ファイル転送・Python実行・回収・停止を確認する。許可がある場合のみ GPU smoke test を行う。
- NVIDIA Kaggle Skill の Antigravity からの利用、および Autopilot のスクリプトの独立利用を確認する。
- 認証や機能が非対応の場合は明示的なブロッカーとして報告する。推測した引数や代替エージェントで成功したことにしない。

完了条件：上記の最小実行が再現可能であり、確認済みコマンド・バージョン・制約を README に記録している。

### Phase 1: コンペ初期化とローカル評価

Kaggle slug から情報・データを取得し、固定 CV、ベースライン、Git、MLflow、状態ファイルを整備する。まずローカル CPU とダミーデータで評価契約を実装・テストする。

完了条件：任意の対応コンペで実験コードを実行し、正しい CV と OOF を保存できる。無効な予測ファイルは拒否される。

### Phase 2: Colab と HMA の統合

評価アダプターを Colab に接続し、HMA の正式評価ゲートへ結果を渡す。最初は少数の実験で確認する。

完了条件：同じランタイムを再利用し、正式評価が指定回数に達すると HMA のセッションが交代する。MLflow に結果が残り、終了時に Colab が解放される。

### Phase 3: 戦略更新・長期記憶・再開

公開順位等の取得、Strategist、KNOWLEDGE/STRATEGY/HANDOFF、チェックポイント、再開処理を追加する。

完了条件：一度終了して PC を停止した後、同じコンペを `resume` して、前回の実験と知見を利用した新規 HMA 実行が始まる。不要なデータ再取得・完了実験の重複を避ける。

### Phase 4: 提出・安全性・使い勝手

候補選択、重複防止、提出承認、履歴照合、`status/report/stop/doctor` を整備する。異常終了・クォータ不足・期限切れ・評価失敗時の動作を確認する。

完了条件：`run <slug>` から提出候補まで自律実行できる。承認なしで提出せず、予算不足時に無断課金せず、異常終了後にも保存済みの実験を参照できる。

### Phase 5: 実コンペでの性能検証

最初は House Prices 等の練習コンペで一連の動作を確認する（メダル取得を目的としない）。次に規約に適合する開催中のメダル対象コンペで試す。選択は実行時の開催状況・ルール・データ規模を確認して行う。

同じ計算・AI 利用予算の範囲で、単一エージェント、HMA、戦略・記憶層付き HMA を比較する。CV、最終 LB、計算時間、評価成功率、重複実験率、再開成功率、消費 CU、利用枠に関する記録を取る。過去コンペを利用する場合は、正解や評価用データの漏洩・既知解法の影響に留意する。結果からメダル獲得性能を評価し、未測定の性能を保証しない。

## 16. テスト方針

| テスト | 確認事項 |
|---|---|
| Unit | slug正規化、予算、期限、状態遷移、metric、提出スキーマ、ハッシュ |
| Adapter contract | CLI出力のパース、バージョン差、終了コード、承認拒否、タイムアウト |
| Mock integration | Kaggle/Colab/HMAの失敗、重複通知、切断、成果物の欠落 |
| Evaluator | 固定分割、OOFの整合性、異常予測、データリークの既知パターン |
| HMA smoke | 指定回数の正式評価で交代すること、無効実験を誤計上しないこと |
| Persistence | 実験保存後の異常終了、MLflowと制御状態の不一致、再開時の復旧 |
| Budget | 時間切れ・CU不足・AI利用上限、最終化用時間、無断課金の禁止 |
| Submission | 重複、上限、承認、通信切断後の照合、結果待ち |
| E2E | 練習コンペで初期化→実験→停止→再開→提出候補生成 |

通常の CI では外部課金や実提出を行わない。実環境の smoke/E2E は明示的に許可された手動テストとする。

### 16.1 AI 利用枠を節約するテスト実行規約（必須）

- 単体・アダプター・統合テストは原則として fake CLI、fixture、mock を使用し、実際の `agy` / `codex` を起動しない。
- Phase 0、smoke、E2E、デバッグ、再試行など、実モデルを呼ぶすべての動作確認で `test` プロファイルを強制する。Strategist、HMA の first/second、Cleaner を使う場合の Cleaner、Reviewer、知識整理等の間接起動も例外にしない。
- Antigravity はアカウントで利用できる Flash / 軽量モデルかつ Low 等の低推論設定を明示する。候補は `Gemini 3.7 Flash (Low)`。Codex は利用可能な mini / 軽量モデル（候補 `gpt-5.4-mini`）かつ `low` を明示する。モデル名は候補であり、現行 CLI・契約・Humanize backend で受理されることを実機で確認する。利用できない場合は別の軽量モデルを明示設定するか、テストを停止する。
- モデル未指定のまま起動すること、Auto / 上位モデルへの暗黙フォールバック、推論レベルの自動引き上げ、従量課金 API への切替を禁止する。Humanize 経由でもすべての子エージェントへのモデル指定が有効であることを確認し、保証できない場合は実モデルテストを行わない。
- テストは短いダミータスク、少数の評価（交代確認時は可能なら fixed-k=1）、CPU、厳しい時間・起動回数上限で実施する。上限は区間をまたぐ再試行や全役割を合算する。既定は10分・6回起動までとし、追加が必要な場合はユーザーの許可を得る。GPU は別途許可された場合のみ使用する。
- 実際に使用されたモデル・推論設定・利用枠消費（取得可能な場合）をログに保存する。要求モデルと実行モデルの不一致が検出された場合は停止する。テストプロファイルの選択で本番のモデル設定を上書きしない。
- 本番用モデルによる性能評価は通常のテストとは分離し、ユーザーが明示的に承認した予算内でのみ行う。

最小 headless テストの例（実機のモデル一覧を確認した場合のみ実行）：

```bash
agy --model "Gemini 3.7 Flash (Low)" -p "Reply with OK only." --output-format json
codex exec --model gpt-5.4-mini -c 'model_reasoning_effort="low"' --sandbox read-only --json "Reply with OK only."
```

上記は直接 CLI を呼ぶ例であり、HMA への指定構文は導入バージョンの公式仕様に従う。テストの合否はスコアの高さではなく、実行・評価・交代・永続化・再開の正しさで判定する。

## 17. 実装担当エージェントへの指示

本設計書を仕様の出発点とし、まず Phase 0 を実行して技術的な接続可能性を確認すること。ユーザーが事前導入した `agy` を使用し、実モデルによるテストでは必ず §16.1 の軽量モデル・低推論・起動予算の制約を守ること。未確認の HMA ゲート形式、CLI 引数、モデル名を推測で実装しない。既存 OSS の公開機能・ライセンス・バージョンを確認し、再利用できるものを優先する。

実装では「実験の探索は HMA、知識と戦略は AI、評価・保存・予算・提出制御はプログラム」という境界を保つ。既存機能と同じものを重複実装しない。最初から万能なフレームワークにせず、表形式の小さなコンペで完全な垂直スライスを完成させること。

変更ごとにテストを追加し、確認した事実、失敗した点、未検証箇所を記録すること。互換性問題に遭遇した場合は、OSS を大規模にフォークする前に薄いアダプターで解消できるか検討する。HMA の fixed-k が実際には動作しない場合、通常のエージェントループで置き換えて HMA 対応済みと称さず、ブロッカーを報告すること。

## 18. 参照資料・未確定事項

- [HMA README](https://github.com/humanfia/hma/blob/main/README.md)：論文再現環境と独自タスク向け fixed-interrupt フローの案内。
- [Humanize Flame-Chase docs](https://docs.humanfia.ai/humanize/flows/flame-chase)：共有ワークスペースを用いた新規セッション間の交代。HMA 固有の仕様は導入時のフローで別途確認する。
- [NVIDIA Kaggle README](https://github.com/NVIDIA/nvidia-kaggle/blob/main/README.md)：調査・公開情報・提出等の Skill。
- [Kaggle Autopilot](https://github.com/edc3000/kaggle-autopilot)：ファイルによる状態保存と再開。日次提出枠を使い切る既定のワークフローは本設計には採用しない。
- [Colab CLI operator Skill](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md)、[Google公式紹介](https://developers.googleblog.com/introducing-the-google-colab-cli/)：リモート実行・転送・ランタイム操作。
- [Antigravity CLI インストール](https://antigravity.google/docs/getting-started/?app=antigravity&tab=cli)、[CLI コマンド](https://antigravity.google/docs/cli/reference/)、[公式 Codelab](https://codelabs.developers.google.com/antigravity-cli-hands-on?hl=en)：WSL での導入・モデル選択の確認。
- [Codex CLI のテスト例](https://developers.openai.com/blog/eval-skills)、[GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini)：軽量テストモデルの候補（契約での利用可否は実機確認）。
- [Antigravity headless mode](https://antigravity.google/docs/cli/headless/)：非対話実行、出力形式、承認の挙動。
- [MLflow local database](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database)、[artifact stores](https://mlflow.org/docs/latest/ml/tracking/artifact-stores/)：ローカルでの実験管理。
- [Kaggle competition progression](https://www.kaggle.com/progression/competitions)：メダル基準。

本設計は上記の公開ドキュメントとこれまでの設計議論を元に作成した。実際の統合実行は未検証であり、HMA の現行評価ゲートと Antigravity の互換性、Autopilot の部分利用、Colab の予算・中断制御は Phase 0 で確定させる。具体的な既定値、対象タスクの初期制限、手動承認を初期設定にする判断は、実装を簡潔かつ安全に進めるための設計上の提案である。
