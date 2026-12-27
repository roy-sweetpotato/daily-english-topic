# Daily US Workplace Icebreaker（完全クラウド自動生成）

毎朝 **7:00（日本時間）** に、PCの電源がOFFのまま GitHub Actions 上で最新の米国トレンド映画・ドラマを1本選定し、Markdown・HTML・一覧ポータル（`index.html`）を自動更新して **GitHub Pages** でスマホからすぐ読めるようにする仕組みです。

---

## ファイル構成

- `.github/workflows/daily-icebreaker.yml`：毎朝 6:45 JST（GitHub Actions の遅延を見込んで少し早めに起動）に自動実行し、結果をコミット＆公開するワークフロー
- `scripts/generate_daily_topic.py`：Gemini API（Google検索グラウンディング付き）で最新トレンドを調査し、過去30日の重複を避けて `.md` / `.html` / `past_topics.md` / `index.html` を生成するスクリプト
- `daily_topics/YYYY-MM-DD_topic.md` / `.html`：日別の記事ファイル
- `past_topics.md`：過去30日間の重複チェック用履歴
- `index.html`：スマホ向けの最新記事＆アーカイブ一覧トップページ
- `requirements.txt`：Python依存パッケージ（`google-genai`）

---

## 初回セットアップ手順（約5〜10分・すべて無料）

### STEP 1：Gemini APIキーを無料取得する
1. [Google AI Studio（API Keys）](https://aistudio.google.com/apikey) に Google アカウントでログインします。
2. **「Create API key（APIキーを作成）」** をクリックし、表示されたキー（`AIza...` で始まる文字列）をコピーして控えておきます。
   - ※ `gemini-flash-latest` 等の Flash 系モデルは無料枠（Free Tier）で利用できます（1日1回だけの実行なので無料枠内に十分収まります）。

### STEP 2：GitHub に Public リポジトリを作成してファイルを上げる
1. [GitHub](https://github.com/new) で新しいリポジトリを作成します。
   - **Repository name**：例 `us-icebreaker`
   - **公開設定**：**Public**（無料プランで GitHub Pages を使うため）
   - 「Add a README file」はチェックなしで作成してOKです。
2. 作成されたリポジトリ画面で **「uploading an existing file」** をクリックし、`c:\AI_Work\us_icebreaker` フォルダの中身（`index.html`, `past_topics.md`, `requirements.txt`, `README.md`, `scripts` フォルダ, `daily_topics` フォルダ, `.github` フォルダ）をすべてドラッグ＆ドロップして **Commit changes** を押します。
   - **注意（重要）**：Windows のエクスプローラーで `.github` フォルダが見えない場合は、エクスプローラー上部「表示 → 表示 → 隠しファイル」にチェックを入れて一緒にアップロードしてください。
   - もし `.github/workflows/daily-icebreaker.yml` だけうまく上がらない場合は、GitHub画面の **Add file → Create new file** でファイル名欄に `.github/workflows/daily-icebreaker.yml` と入力し、ローカルの同ファイルの中身を貼り付けて保存すればOKです。

### STEP 3：APIキーを GitHub Secrets に登録する
> **重要**：APIキーはコード内に直接書かず、必ず Secrets に登録します（Publicリポジトリでも Secrets は外部に公開されません）。

1. GitHub リポジトリの **Settings** タブ → 左メニュー **Secrets and variables → Actions** を開きます。
2. **New repository secret** をクリックし、以下を入力して保存します。
   - **Name**：`GEMINI_API_KEY`
   - **Secret**：STEP 1 でコピーした APIキー

### STEP 4：GitHub Actions の書き込み権限を確認する
1. リポジトリの **Settings → Actions → General** を開きます。
2. 下部の **Workflow permissions** が **Read and write permissions** になっていることを確認（なっていなければ選択して **Save**）。

### STEP 5：GitHub Pages を有効にする
1. リポジトリの **Settings → Pages** を開きます。
2. **Build and deployment → Source** を **Deploy from a branch** にします。
3. **Branch** を **`main`**、フォルダを **`/ (root)`** にして **Save** をクリックします。
4. 1〜2分後に画面上部に公開URLが表示されます：
   ```
   https://<あなたのGitHubユーザー名>.github.io/<リポジトリ名>/
   ```

### STEP 6：手動テスト実行で動作確認する
1. リポジトリの **Actions** タブ → 左メニュー **Daily US Icebreaker** を開きます。
2. 右上の **Run workflow** ボタンをクリックして実行します（すでに当日分がある状態で試す場合は「上書き再生成する」にチェック）。
3. 緑色のチェックマークが付いたら、STEP 5 のURLをスマホのブラウザで開いて確認します！

---

## スマホで毎朝ワンタップで開くコツ

- **iPhone（Safari）**：STEP 5 のURLを開き、共有ボタン（□に↑）→ **「ホーム画面に追加」**
- **Android（Chrome）**：STEP 5 のURLを開き、右上メニュー（︙）→ **「ホーム画面に追加」**

アプリのようにアイコンが並ぶので、毎朝7:00過ぎにタップするだけで最新トピックと英語フレーズ解説をすぐチェックできます。

---

## 補足・カスタマイズ

- **モデルを変更したい場合**：`Settings → Secrets and variables → Actions → Variables` で `GEMINI_MODEL` 変数（例：`gemini-3.8-flash`）を追加すると、スクリプトを書き換えずに利用モデルを切り替えられます。未設定時は `gemini-flash-latest` を自動で選択します。
- **実行時刻**：GitHub Actions の cron は混雑時に数分〜15分ほど遅れることがあるため、毎朝 **6:45 JST**（`45 21 * * *` UTC）に起動し、7:00 JST 頃に最新記事が公開されるように調整しています。
