# Bench2Drive data provenance

These files are copied verbatim from **Bench2Drive 0.0.4**
(`https://github.com/Thinklab-SJTU/Bench2Drive`), directory
`leaderboard/data/`, and are used by `envs/bench2drive`.

| File | Original path | SHA-256 |
|---|---|---|
| `bench2drive220.xml` | `leaderboard/data/bench2drive220.xml` | `ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88` |
| `bench2drive_0.0.4_val.xml` | `leaderboard/data/bench2drive_0.0.4_val.xml` | `885debbc3d87f14351b521d8da0dc9d25fcee1f0d926ed1c92cc9ff62504ca45` |
| `routes_training.xml` | `leaderboard/data/routes_training.xml` | `06003fb907c70fb7cc084fe58bb366b7b4d41ec6d6ace306d55a440ea31727a1` |
| `routes_validation.xml` | `leaderboard/data/routes_validation.xml` | `6122cffc1be24f1055a24c9744fa54f41fef152eb66a347d0d6393b124760017` |
| `drivetransformer_bench2drive_dev10.xml` | `leaderboard/data/drivetransformer_bench2drive_dev10.xml` | `6dc398c3835578f026d6268c9a8db4bcabf2113a2f9a141611b66fe48bc68327` |
| `weather.xml` | `leaderboard/data/weather.xml` | `14ed1c85ba5c8c9aa97e6b95ce0d9d85742310a9f13154690ec1f34577eb505b` |

Notes:

- `bench2drive220.xml`: 220 routes, 44 scenario types (the classic benchmark set).
- `bench2drive_0.0.4_val.xml`: 220 routes (42 types present in this file), the
  0.0.4 validation set.
- `routes_training.xml` / `routes_validation.xml`: 90 / 20 long routes (5–10 km)
  with sparse keypoints and many scenario instances per route.
- `drivetransformer_bench2drive_dev10.xml`: the 10-route Dev10 split.
- `weather.xml`: `weather_id -> weather timeline` table from Bench2Drive.

The data is distributed under Bench2Drive's CC-BY-NC-ND license; see the
upstream repository's `LICENSE` and README for citation and usage terms. The
Python code in `envs/bench2drive` is part of HR and is not copied from
Bench2Drive.
