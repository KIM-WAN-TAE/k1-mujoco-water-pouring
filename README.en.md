[한국어](README.md) · **English**　 /　[All projects](https://github.com/KIM-WAN-TAE?tab=repositories)　 /　[CI](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/actions/workflows/checks.yml)

# K1 water pouring in MuJoCo

## When to use it

K1 learns to open a bottle, pour water and replace the cap in MuJoCo. A good pour can still end with a crooked cap, so the pipeline checks the pour and the closing motion separately.

> **Example** · If mirrored layouts yield 80 mL and 70 mL, both demonstrations are excluded. A pair is kept only when both pours fall within 75–85 mL.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Select pairs](validation/dataset.py#L13-L74) | Keep 48 mirrored pairs. The 96 demonstrations describe training data, not successful policy evaluations. |
| [Compare policies](policy/pipeline.py#L64-L221) | Clone the demonstrations once. Start PPO and demonstration-augmented policy gradient (DAPG) from identical weights. |
| [Score closure](policy/common/rewards.py#L8-L34) | Combine offset, tilt and contact. Penalize false turns where rotation fails to seat the cap. |

**My contribution** · I balanced the mirrored layouts and designed the cap-seating reward. The metadata check below reproduces the selection rules without replaying every episode.

[Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.md#시스템-아키텍처) · **English**

Both pours must deliver 75–85 mL for a pair to qualify. The 48 accepted pairs train one model, and **PPO and DAPG start from identical weights**. Only one independent evaluation run is published, so the data cannot establish a success-rate difference.

[![K1 · MuJoCo · Comparing PPO and DAPG from the same starting policy](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Select mirrored pairs** · Demonstrate each layout with opposite hands. Keep the pair only if both trials exist and each delivers 75–85 mL to the cup. The 48 accepted pairs yield 96 demonstrations.
2. **Build a common starting point** · Train a behavior-cloning policy on paired observations and actions. Initialize PPO and DAPG with the same weights.
3. **Improve the policies** · PPO limits each reward-driven update. DAPG also retains a demonstration objective. Recapping rewards account for alignment and contact so the pour alone cannot determine the outcome.
4. **Separate evaluation** · Select checkpoints on development layouts and replay them on held-out layouts. Only one of 240 planned independent trials is published, which is insufficient to estimate overall success.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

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

<details>
<summary>Component interfaces and source files</summary>

| Component | Input | Output and design decision |
| --- | --- | --- |
| [Dataset validator](validation/dataset.py) | Index, metadata and split records | Check pair completeness, unique IDs and volume bounds before training. |
| [Pipeline](policy/pipeline.py) | Demonstrations and experiment settings | Initialize from demonstrations and compare policy updates on matched layouts. |
| [Evaluation record](docs/validation_evidence/evaluation.json) | Independent rollout records | The published sample verifies one execution. The 96 accepted teacher episodes do not measure policy success. |

[`dataset.py`](validation/dataset.py) · [`rewards.py`](policy/common/rewards.py) · [`pipeline.py`](policy/pipeline.py)

</details>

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
