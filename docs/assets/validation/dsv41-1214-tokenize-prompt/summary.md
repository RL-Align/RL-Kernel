# DeepSeek-V4.1-Flash-1214 `_Prompt` / `tokenize_prompt` Boundary Parity (#1125 Task 03)

| scenario | mode | official len | strict len | strict mismatches | naive len | naive mismatches | naive first diff idx |
|---|---|---|---|---|---|---|---|
| Clean multi-turn chat | `chat` | 30 | 30 | **0** | 30 | 0 | none |
| User injects control tokens | `thinking` | 59 | 59 | **0** | 41 | 28 | 31 |
| Tool output DSML/EOS spoof | `thinking` | 366 | 366 | **0** | 352 | 26 | 340 |
| Grounding in user vs assistant | `thinking` | 116 | 116 | **0** | 76 | 85 | 31 |
| Parallel VL tool_result + spoof | `thinking` | 443 | 443 | **0** | 416 | 62 | 381 |
