# H100 runs (RFC #872 tasks 17 and 18)

Three runs on 2 x 4 H100, reduced for the task 20 tests (`test_full_comparison.py`).

`runs.json` holds the run facts and, instead of one row per update, the mean update time,
checkpoint time and generated tokens of each segment: the first update, the updates both B0 and
B1 have (2-28), the rest. Scores: step 0 and the last three evaluations, which set the frozen
targets. The directories hold the settings of the two pilot a runs as recorded.

| run | what it is | source |
|---|---|---|
| `t17-pilot_a-B0-s1` | B0 native, async, 300 updates, completed | task 17 results `0b5cbd5ca` |
| `t17-full_sync_control-B0-s1` | B0 native, sync control, 150 updates, completed | task 17 results `0b5cbd5ca` |
| `t18-pilot_a-B1-s1-attempt1` | B1 strict, stopped by hand after 28 updates (`STOP.txt`, wording shortened) | task 18 attempt 1 results `94cf21016` |
