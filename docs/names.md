# Track and kart names by region

[Model guide](models.md) · [Driving techniques](techniques.md) · [Research log](index.md)

**Keep the ID in your experiment.** A label helps you find a course in a menu;
it is not a safe key for physics, saved commands or train/test membership.
Use the local lookup for the full catalogue. The examples below are a reading
key for the research notes, not a mirrored game database.

## Roads in the experiments

| KartSim ID | Taiwan import | Chinese UI | Korean UI | English UI |
|---|---|---|---|---|
| `village_R01` | 新城鎮 高速公路 | 城镇 高速公路 | 빌리지 고가의 질주 | Village Highway |
| `village_R01_rvs` | [反]新城鎮 高速公路 | [反]城镇 高速公路 | [역방향] 빌리지 고가의 질주 | [Reverse] Village Highway |
| `village_R12` | 新城鎮 城鎮南山 | 城镇 南山 | 빌리지 남산 | Village Namsan |
| `forest_R02` | 新森林 髮夾彎 | 森林 发夹 | 포레스트 지그재그 | Forest Hairpin Turns |
| `china_R07` | — | 龙行华夏 日光城 | 차이나 라사 | China Sunlight City |
| `wkc_R04` | — | WKC 灵岩环道 | WKC 코리아 서킷 | WKC Yeongam Circuit |

`facelift_village_R01` is a registered alias for `village_R01` and supplies
the Taiwan label. The reverse has its **own** ID and Taiwan alias. Other
regional variants with the same source folder are not automatic matches.
Keep both directions in the same [split family](research/families.md).

## Karts in the experiments

| KartSim ID | Taiwan import | Chinese UI | Korean UI | English UI | Identity note |
|---|---|---|---|---|---|
| `0` | — | 练习用卡丁车 V1 | 연습카트 V1 | Practice Kart V1 | `practiceV1`, not the three legacy practice entries |
| `1398` | — | 碳黑电音 V1 | 카본 블랙 전자 음악 V1 | Carbon Black Electronic Music V1 | `carbonBeatV1`, the [board candidate](research/ai-board.md) |
| `83` | — | — | — | — | `adbo1` is an internal identifier, not a verified name |
| `795` | — | 神秘车辆 | 신비의 차량 | Mysterious Vehicle | `dummyBox_facebook` |
| `55795` | 神秘车辆(台服) | — | — | — | Regional variant of 795; distinct physics ID |
| `51167` | 紙箱 X(台服) | — | — | — | Source Taiwan ID 1167 |
| `51458` | 反轉紙箱 X(台服) | — | — | — | Source Taiwan ID 1458 |

The variant relationship is not permission to substitute the base kart.
The Taiwan column reports a title attached to an imported ID or a registered
alias; it is not an automatic character conversion. The other columns are
**KartSim display labels**. The Korean and English tables include translations;
they are not a list of independently verified commercial server names.
A dash means no supported label in that column, not that the vehicle or road
was absent from a region.

## Local lookup

```bash
just names village_R01 forest_R02 1398 83
just names --search 'Village Highway'
just names --search '髮夾彎'
just names --search '포레스트 지그재그'
just names --tw-kart 1167
just names --report runs/stress/summary.json --json
just names --stats
```

`--search` ignores case and whitespace, and returns all matching entries.
`--tw-kart` checks explicit import links only. Bare numbers are **KartSim**
IDs. `--report` extracts references from local race, training and evaluation
JSON and prints a separate lookup; the input stays unchanged. An unknown ID
remains visible and the command returns an error rather than silently guessing.

Use a full local [pinned checkout](https://github.com/kbl13350/KartSim/tree/6c631c8ca1c8ad5986823602b1b5da181052a9e4)
via `--upstream PATH` or `KARTSIM_ROOT`. In a superproject the recipe can
discover `third_party/KartSim`. An ordinary sparse install may lack the two
server directory blobs: point to the full checkout if prompted. No game server,
login, LFS game packs or automatic network fetch is required for lookup.

```python
from kartsim_gym.names import Catalogue

catalogue = Catalogue.load()  # KARTSIM_ROOT points to the pinned checkout
road = catalogue.lookup("track", "village_R01")
if road is not None:
    print(road.display("zh-TW"))  # 新城鎮 高速公路 (village_R01)
```

## Coverage at the pin

| Kind | Distinct lookup IDs | Taiwan | Chinese UI | Korean UI | English UI | No display label |
|---|---:|---:|---:|---:|---:|---:|
| Tracks, all modes | 796 (+125 aliases) | 327 | 553 | 451 | 451 | 0 |
| Karts | 2,413 | 861 | 1,197 | 1,191 | 1,191 | 355 |

Columns overlap. Counts describe name availability, not trainability or
eligibility. The local reader joins the two server directory tables with
[track labels](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/i18n/catalogs/tracks.ts),
[item labels](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/i18n/item-names.ts)
and the client's [Taiwan import metadata](https://github.com/kbl13350/KartSim/tree/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/resources).
The full tables remain in that checkout. Do not use a translated string as
the key for a replay or to merge [kart performance](research/reverse-driving.md).

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](learn/evaluation.md)
<!-- related-lessons:end -->
