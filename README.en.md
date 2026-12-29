[한국어](README.md) · **English**　 /　[All projects](https://github.com/KIM-WAN-TAE/KIM-WAN-TAE/blob/main/README.en.md)　 /　[CI](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/actions/workflows/checks.yml)

# K1 water pouring in MuJoCo

## Code overview

K1 handles a bottle and cap with both hands, pours toward an 80 mL target and reseals the bottle. A residual MLP uses visual, joint and tactile observations. The training pipeline initializes from demonstrations, then compares PPO and DAPG.

**Contribution** · I paired mirrored demonstrations and initialized PPO and DAPG from identical behavior-cloned weights. Pour volume and successful resealing are evaluated separately.

[`dataset.py`](validation/dataset.py) · [`rewards.py`](policy/common/rewards.py) · [`pipeline.py`](policy/pipeline.py)

[Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

**Why keep the left and right pours together?** A layout enters the dataset only when both hands pour 75–85 mL on their respective trials. The 48 accepted pairs give 96 teacher demonstrations. PPO and DAPG start from the same cloned policy. The published evaluation covers one independent rollout.

[![Paired demonstrations and policy evaluation](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>View the Mermaid diagram</summary>

```mermaid
flowchart TB
    A(["Left-hand demonstration · 100 Hz control · 25 Hz observations"])
    B(["Mirrored right-hand demonstration · 100 Hz control · 25 Hz observations"])
    C{"validation.dataset · Matching IDs and both pours within 75–85 mL?"}
    D[("48 mirrored pairs · 96 teacher episodes")]
    E(["Exclude layout · Missing partner or out of range"])
    F["Behavior cloning · Learn from demonstrations · 288 inputs"]
    G["PPO · Limit the size of each policy update"]
    H["DAPG · Use demonstrations during updates"]
    I{"Checkpoint selection · Compare both policies on development cases"}
    J(["Held-out evaluation · Published record covers 1 of 240 cases"])
    classDef source fill:#f2f5f9,stroke:#728399,color:#2b435e,stroke-width:2px
    class A,B,D source
    classDef operation fill:#ebf4ff,stroke:#447bbc,color:#123f77,stroke-width:2px
    class F,G,H operation
    classDef decision fill:#fff5dc,stroke:#b7761a,color:#7a4505,stroke-width:2px
    class C,E,I decision
    classDef result fill:#e4f7f1,stroke:#238270,color:#085949,stroke-width:2px
    class J result
    A -->|"left ID"| C
    B -->|"right ID"| C
    C -->|"accept pair"| D
    C -->|"reject"| E
    D -->|"training split"| F
    F -->|"initialize"| G
    F -->|"initialize"| H
    G -->|"rollouts"| I
    H -->|"rollouts"| I
    I -->|"selected policy"| J
```

</details>

### Component interfaces

| Component | Input | Output and design decision |
| --- | --- | --- |
| [Dataset validator](validation/dataset.py) | Index, metadata and split records | Check pair completeness, unique IDs and volume bounds before training. |
| [Pipeline](policy/pipeline.py) | Demonstrations and experiment settings | Initialize from demonstrations and compare policy updates on matched layouts. |
| [Evaluation record](docs/validation_evidence/evaluation.json) | Independent rollout records | The published sample verifies one execution. The 96 accepted teacher episodes do not measure policy success. |

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring.git
cd k1-mujoco-water-pouring
```

</details>

**Python 3.12** · From the repository root

```bash
python3 -m validation.dataset --metadata-only
```

Expect `PASS` for 96 demonstrations in 48 pairs. This mode skips raw episode files and their hashes.

### Run the full workflow

Follow the installation notes for `./setup.sh --full`, then render a frame with `./run.sh view --headless --output outputs/scene.png`. Replay and training require the original episodes.

## Demonstration

[![Replay of teacher demonstration left_0004](docs/media/water_pouring_demo.gif)](docs/media/water_pouring_demo.mp4)

[Full MP4](docs/media/water_pouring_demo.mp4) · [Rendering provenance](docs/media/provenance.json) · This is a teacher replay. Independent learned-policy evaluation is separate.

## Reproduce the dataset summary

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests -v
```

| Accepted teacher episodes | Commands | Observation frames | Captured volume |
| ---: | ---: | ---: | ---: |
| 96 across 48 mirrored pairs | 278,028 | 69,548 | Mean 81.59 mL, range 75.34–84.83 mL |

The [collection log](data/water_pouring_96/provenance/source_progress.json) records 161 attempts. Keeping paired layouts balances sides. The [validator](validation/dataset.py) compares the CSV index, manifest and split. It checks both hands, a 75–85 mL window and matching IDs. The public files allow metadata checks only.

## Training and evaluation

1. [Collect and label](data/generation/) teacher trajectories, with 100 Hz control and 25 Hz observations.
2. [Initialize and run rollouts](policy/pipeline.py) with a 288-dimensional input. Review [reward shaping and GAE](policy/common/rewards.py).
3. Compare [PPO](policy/ppo/train.py) and [DAPG](policy/dapg/natural_gradient.py). The [update smoke test](docs/validation_evidence/updates.json) combines demonstration labels with synthetic rollouts.
4. Select checkpoints on development data. The [independent evaluation record](docs/validation_evidence/evaluation.json) covers one of 240 cases. It cannot establish the full success rate.

## Full runtime

On Ubuntu 24.04 x86-64 with Python 3.12 and NVIDIA drivers, restore the external packages, native libraries, raw demonstrations and training copies described in the [handoff guide](docs/HANDOFF.md). A Git checkout alone cannot run the following commands.

```bash
./setup.sh --full
./run.sh check --hash
./run.sh replay left_0004 right_2000
./open_mujoco.sh --play
./run.sh train --workers 4
```

[Scene assets](simulation/) · [Technical report](docs/technical_report/) · [Asset sources](docs/asset_sources.json)
