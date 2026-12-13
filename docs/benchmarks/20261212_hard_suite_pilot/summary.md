## Pilot summary

- incumbent: `swift-qwen4-35b-gsq-iq3xxs-xhigh`
- challenger (evaluated arm): `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`
- hard protocol: `sha256:359ae2228188aeadbf13b8b4b2d20396fcf9dd08015337323ec6686e9388e0bb`

### Paired differences (challenger - incumbent)

| Suite | n paired | missing | mean inc | mean cha | diff mean | diff sd | s/item inc | s/item cha | n required | wall min/arm inc | wall min/arm cha |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 20 | 0 | 0.817 | 0.978 | 0.161 | 0.315 | 46.3 | 56.4 | 62 | 47.8 | 58.3 |
| C | 20 | 0 | 1.000 | 1.000 | 0.000 | 0.000 | 43.7 | 44.5 | 0 | 0.0 | 0.0 |

n required: `n_paired_ni(sd, margin=0.1, alpha_one_sided=0.05, power=0.8)`.

### Suite A family knobs (recorded only)

Per suite A family, from the challenger arm only: family mean > 0.80 -> harder, < 0.30 -> easier, otherwise keep. Recorded only; no family file is edited.

| Family | challenger mean | incumbent mean | knob action |
|---|---|---|---|
| H1 | 0.944 | 0.556 | harder |
| H2 | 0.944 | 0.778 | harder |
| H3 | 1.000 | 0.750 | harder |
| H4 | 1.000 | 1.000 | harder |
| H5 | 1.000 | 1.000 | harder |

### Suite B go/no-go

Suite B (gpumod-evnw) is GO only if the projected suite B paired sd, max(suite A paired sd, suite C paired sd), is <= 0.35; otherwise (including when either sd is missing) it is NO-GO.

Projected suite B paired sd: 0.315 -> **GO**
