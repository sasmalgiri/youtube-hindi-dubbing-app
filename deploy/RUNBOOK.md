# VoiceDub hosted service — runbook

One Windows machine runs everything: the backend on `127.0.0.1:8000`, the web app on `127.0.0.1:3000` (it proxies `/api` to the backend), and Cloudflare Tunnel, which carries all public traffic to the web app. Nothing listens on a public port.

## First-time setup

1. **Keys.** Put every key in `backend\.env` (never in chat or git). Then run
   `cd backend; python setup_check.py --live` until it shows no red lines.
   Required in hosted: Razorpay (live), SMTP, Google OAuth client id, `VOICEDUB_ADMIN_TOKEN` (any long random string), `VOICEDUB_CORS_ORIGINS=https://app.example.com`, and the dubbing providers:
   `GROQ_API_KEY` (paid tier: transcription), `OPENAI_API_KEY` (translation), `SARVAM_API_KEY` (voices).
   Hosted dubs are **cloud-only** (`backend/cloud_stack.py`): Groq Whisper, then OpenAI (`gpt-4.1-mini`), then Sarvam Bulbul (`bulbul:v3`, speaker `shubh`). No GPU, no Edge. If a provider stays down after its retries, the job fails and the customer's time is returned; nothing switches to another engine.
   Pilot: `VOICEDUB_PREVIEW_LANGUAGES=hi` lets invited users dub Hindi before the listener sign-off; checkout stays closed until a language is signed off in `backend/quality/signoffs.json` with the exact voice, e.g. `"voice": "sarvam:bulbul:v3:shubh"`.
   Optional: `VOICEDUB_ALERT_EMAIL` (where alerts go), `VOICEDUB_CURRENCIES=INR,USD,EUR,GBP` (once prices are approved), `VOICEDUB_BACKUP_DIR` (a folder that syncs off this machine), `NEXT_PUBLIC_BRAND`.
2. **Build the web app.** `cd web; npx next build`
3. **Tunnel.** Follow the comments in `deploy\cloudflared.yml` (login, create, route DNS, install as a service).
4. **Start on log-on and back up nightly.** In an elevated PowerShell: `deploy\install-tasks.ps1`.
5. **Check.** Open `https://app.example.com/pricing`, sign in, then `https://app.example.com/admin` with the admin token. You should see no active alerts once the first backup has run (run `deploy\backup-nightly.ps1` once by hand).

## Every day (2 minutes)

Open `/admin`. It shows active alerts, the queue, dubs in the last 24 h, failures with their errors, orders and money by currency, disk, last backup, and billing reconciliation (should say **0 problems**). The same checks run every 5 minutes and email `VOICEDUB_ALERT_EMAIL` (at most every 6 h per alert); every alert is also kept in `backend\alerts.jsonl`.

## When an alert fires

| Alert | What to do |
|---|---|
| Disk nearly full | Delete old `backend\outputs\<job>` folders past the retention period; move backups off the disk. |
| Queue stuck | Look at `backend\logs\backend.err.log`. Restart: stop the `VoiceDub` task and start it again. Stuck jobs are requeued once, then released (time refunded). |
| Running job past its lease | The worker died; a restart recovers it as above. |
| N dubs failed in 24 h | Open the failures on `/admin`. The error names the step: "Transcription failed (Groq…)", "Translation failed (OpenAI…)" or "Voicing failed (Sarvam…)". The same error on every job means a provider outage or an empty prepaid balance — check that provider's status page and dashboard. Customers are not charged for failed dubs. |
| No backup / backup old | Run `deploy\backup-nightly.ps1` by hand; check the `VoiceDub Backup` task's last result. |
| Payment dispute | Answer it in the Razorpay dashboard. The time from that payment has already been removed. |
| Reconciliation problems | Do not edit the databases. Run `python -m billing.reconcile` for detail; the ledger is append-only, fix with a correcting entry. |

## Restore from a backup

1. Stop the `VoiceDub` task.
2. `cd backend; python -m ops.backup restore <BACKUP_DIR>\backup_YYYYMMDD_HHMMSS --target .`
3. `python -m ops.backup verify <same backup> --target .` — must report no differences.
4. Start the task. Jobs that were running are requeued.

## Updating the app

`git pull`, `cd web; npx next build`, then restart the `VoiceDub` task. Never upgrade torch (pinned 2.4.1+cu121; install with `-c backend\constraints.txt`).

## Limits worth knowing

- Request limits per visitor (per minute): 5 sign-in codes, 20 uploads, 30 quotes, 20 checkouts, 600 API calls overall (`backend\ratelimit.py`).
- Uploads up to 2048 MB (`VOICEDUB_MAX_UPLOAD_MB`). Files over 50 MB are sent in 50 MB pieces (each piece retried, so a flaky connection resumes), which keeps every request under Cloudflare's 100 MB limit. Unfinished uploads are removed after 24 h.
- Dubs at the same time: `VOICEDUB_MAX_PIPELINES` (default 1). Raise to 2, then 4, only after real hosted dubs pass at the lower number; watch `/admin` and the provider rate limits.
- Re-voicing is off in hosted for the cloud-only launch (it only works on Hindi Dialogue jobs, which need the GPU).
- Keep a balance on OpenAI and Sarvam (both prepaid): when one runs out, every dub fails at that step.
