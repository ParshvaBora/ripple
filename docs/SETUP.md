# Setting up sign-in with Zerodha and Upstox

Ripple only **reads** holdings and open positions. It cannot place orders or move money,
and it never sees the broker password (the broker's own login page handles that). Keys go
in `.env` (gitignored), never in git or chat.

Without any keys the app still works: people can upload a holdings CSV, type a list, or
try the sample book.

## 1. Zerodha (Kite Connect)
1. Go to https://developers.kite.trade and sign up for a developer account. This is a
   separate login from your Zerodha trading account.
2. **Create new app** → type **Personal** (free; Ripple needs no market data from
   Zerodha).
   - App name: `Ripple`
   - Zerodha Client ID: your trading user ID
   - Redirect URL: `http://localhost:8501/` (on a server: the app's public URL, with
     the trailing slash)
   - Postback URL: leave empty
3. Copy the **API key** and **API secret** into `.env`:
   ```
   KITE_API_KEY=...
   KITE_API_SECRET=...
   ```
4. Run `make app` → **Sign in with Zerodha** → log in on Zerodha's page → you land back
   on your dashboard.

**Limit:** a Kite Connect app works only for the account that created it. Other users
see "The user is not enabled for the app". To open it to other users, email Kite
Connect's compliance team with the product and a demo; they decide case by case.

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
3. Run `make app` → **Sign in with Upstox**.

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
- Broker sign-in: both brokers' apps are single-user (yours). If you want it on the
  hosted app, add the public URL with the trailing slash as a redirect URL in the broker's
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
