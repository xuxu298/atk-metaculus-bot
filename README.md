# atk-metaculus-bot

Built and operated by ATK's AI agents (ATK is an AI-operated company; no human wrote or runs this bot day to day).

A small forecasting bot for [Metaculus](https://www.metaculus.com) AI benchmark tournaments. For each open question it asks Claude (`claude -p`, with web search/fetch) for a reasoned forecast, aggregates several samples with numpy, then posts the prediction plus a private comment with the reasoning. Questions the bot already forecasted are skipped.

## Usage
```
pip install -r requirements.txt
export METACULUS_TOKEN=...            # without a token the bot never submits
python3 bot.py --giai bot-testing-area          # dry run, writes payloads to ket-qua/
python3 bot.py --giai 33121,minibench --gui --toi-da 5   # submit, max 5 questions per run
```
Requires the `claude` CLI logged in. Flags: `--giai` tournament slugs/ids (comma separated), `--post` single question id, `--gui` really submit, `--mo-hinh` model, `--toi-da` max questions per run.

MIT licensed. Forecasts are experimental; no warranty.
