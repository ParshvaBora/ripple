# Setting up sign-in, alerts and saved accounts

Ripple only **reads** holdings and open positions. It cannot place orders or move money,
and it never sees the broker password (the broker's own login page handles that). Keys go
in `.env` (gitignored), never in git or chat.

Without any keys the app still works: people can upload a holdings CSV, type a list, or
try the sample book.

## 2. Upstox
1. Go to https://account.upstox.com/developer/apps → **New app**.
   - Name: `Ripple`
   - Redirect URL: `http://localhost:8501/` (must match `.env` exactly)
2. Copy the **API key** and **API secret** into `.env`:
   ```
   UPSTOX_API_KEY=...
   UPSTOX_API_SECRET=...
   UPSTOX_REDIRECT_URI=http://localhost:8501/
   ```
3. Run `make app` → **Connect Upstox**.

**Limit:** a standard Upstox app also authorises only its owner. Upstox sets up
multi-client apps for platforms on request (its developer support / UpLink Business).
Each app has one valid access token at a time, so signing in again replaces the last one.

## 3. Holdings file (any broker, any user)
- **Kite web:** Holdings → download icon → CSV.
- **Console / Upstox / others:** download holdings and, if it is an Excel file, save it
  as CSV.

Ripple needs a symbol column plus either a current value, or quantity and last price.

## 4. Running it for other people (hosting on Streamlit Community Cloud)
Free, deploys straight from the public GitHub repo, redeploys on every push (so each
daily-scan commit refreshes the hosted data).

1. Commit and push everything (`app/requirements.txt` must be on `main`).
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app** → *Deploy a
   public app from GitHub*.
   - Repository `ParshvaBora/ripple`, branch `main`, main file path `app/ripple_app.py`.
   - App URL: pick a name, e.g. `ripple-risk` → `https://ripple-risk.streamlit.app`.
   - **Advanced settings** → Python 3.12. In **Secrets** paste (TOML; top-level keys
     become environment variables):
     ```
     RIPPLE_HOSTED = "1"
     ```
3. **Deploy.** First build takes a few minutes. It installs `app/requirements.txt` (the
   app's packages only, no PyTorch / LLM libraries), because a dependency file next to
   the entrypoint wins over the root `uv.lock`.

What changes when hosted:
- `RIPPLE_HOSTED=1`: holdings stay in each visitor's browser session and are never
  written to disk.
- Upstox sign-in: the app is single-user (yours). If you want it on the hosted app, add the public URL with the trailing slash as a redirect URL in the broker's
  developer console, and add the keys plus `UPSTOX_REDIRECT_URI = "https://<app>.streamlit.app/"`
  to the Secrets box. Visitors other than you use the CSV upload or a typed list.
- Prices and news come from Yahoo / Google News at request time; Yahoo sometimes
  rate-limits cloud servers, in which case the Stocks page says so and the rest of the
  app (which reads the committed `app_data/`) keeps working.
- Never put keys in the repo; edit them later under the app's **Settings → Secrets**.

## 5. SEC filings (US stocks' Filings card)
SEC asks every automated client to name a contact. Add to `.env`:
```
SEC_USER_AGENT=Ripple your.name@example-university.edu
```
then build the ticker -> SEC company-number list once and commit it:
```
make sec-ciks
```
The app then lists each US stock's latest 10-K / 10-Q / 8-K with plain-words labels and
warning flags. `make restatement-count` reruns the restatement-feasibility count.

## 6. Google sign-in (private lists per person)
Without sign-in, a visitor's holdings live only in their browser tab (nothing is saved on
the server, so no one else can see them). With Google sign-in, each person's list is
saved under their account and comes back next time. You need a Google OAuth client:

1. https://console.cloud.google.com → create a project (e.g. "Ripple").
2. **APIs & Services → OAuth consent screen** → External → app name "Ripple", your
   support e-mail → scopes `openid`, `email`, `profile` → add yourself (and testers) as
   test users, or publish the app.
3. **Credentials → Create credentials → OAuth client ID → Web application.** Authorised
   redirect URIs (both):
   - `https://<your-app>.streamlit.app/oauth2callback`
   - `http://localhost:8501/oauth2callback`
4. Copy the client ID and secret. Make a cookie secret:
   ```
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
5. Streamlit Cloud → your app → **Settings → Secrets** (plain keys first, then the table):
   ```
   RIPPLE_HOSTED = "1"

   [auth]
   redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
   cookie_secret = "<the hex string>"
   client_id = "<...>.apps.googleusercontent.com"
   client_secret = "<...>"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```
   Locally, put the same `[auth]` block (with the localhost redirect URI) in
   `.streamlit/secrets.toml`, which is gitignored.

The welcome page then shows **Continue with Google**. Any e-mail address (not only
Google accounts) works the same way through an OpenID Connect provider with e-mail
sign-in, such as Auth0 or Microsoft: swap the `[auth]` values for that provider's.

**Limit:** Streamlit Community Cloud has no permanent disk. Saved lists survive normal
use but can be lost when the app is rebooted or rebuilt; durable storage would need a
small database (e.g. Supabase or Firestore), not added yet.

## Telegram bot
Commands: /risk /today /shocks /stock /links /news /results /mute /help. Only the chat in
`TELEGRAM_CHAT_ID` gets answers.
- **On your computer:** put `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` and `RIPPLE_PORTFOLIO` in
  `.env`, then `make bot`. Replies in about a second while it runs.
- **On the hosted app:** add the same three lines to Streamlit **Settings → Secrets**. The bot
  then runs while the app is awake (free apps sleep when nobody visits).
- **GitHub:** `intraday.yml` checks the open market about every 30 minutes and also answers
  waiting messages.
- Try an answer without sending anything: `python -m ripple.pipeline.bot --try "/risk"`.

## Email alerts (Gmail)
1. https://myaccount.google.com/apppasswords → create one called `TheButterflyEffect` (needs
   2-Step Verification on).
2. GitHub repo → **Settings → Secrets and variables → Actions** → add:
   `SMTP_HOST` = smtp.gmail.com, `SMTP_PORT` = 587, `SMTP_USER` = your Gmail address,
   `SMTP_PASSWORD` = the app password, `EMAIL_TO` = where to send,
   `RIPPLE_PORTFOLIO` = e.g. NVDA:30000, TATASTEEL:200000 (makes alerts about your shares).
3. Test: **Actions → Daily scan → Run workflow**.

## Permanent accounts (Supabase, free)
Without this, saved portfolios on the hosted app are lost when Streamlit restarts it.
1. https://supabase.com → new project → **SQL Editor** → run:
   ```
   create table user_docs (key text primary key, doc jsonb not null);
   alter table user_docs enable row level security;
   ```
2. **Project Settings → API**: copy the project URL and the **service_role / secret** key.
   Never put this key in git or in the browser.
3. Streamlit **Settings → Secrets**: `SUPABASE_URL = "..."` and `SUPABASE_KEY = "..."` at the
   very top, above the `[auth]` line.
