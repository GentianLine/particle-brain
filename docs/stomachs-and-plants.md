# Exploration: Stomachs & Plants

**Status:** design sketch — not yet implemented. This document specifies forces, ranges, state
coding, and brain-mechanics changes so an implementer (or agent) can build it without further
decision.

---

## 1. Goal in one paragraph

Add two new special categories — **Stomach** and **Plant** — that interact with a designated
food-color matter particle. Stomachs are consumers: they eat nearby food (marking it inert) and,
when adjacent to a brain, drive that brain's needs toward the food color, repair damaged motor
neurons, and boost motor gain + sense sensitivity. Plants are producers: they absorb food within
their radius and later release it as active "seeds" (un-consumed). The net effect is a slow
metabolic cycle — stomachs deplete local food, plants regenerate it — with weak directional
forces that bias drift and clumping rather than dominating it.

---

## 2. New categories & type bands

Extend `Category` and `TypeBands`:

```
Matter:       [0 .. num_types)
Brain:        [num_types .. num_types + num_brains)
Stomach:      [brain_hi .. brain_hi + num_stomachs)
Plant:        [stomach_hi .. stomach_hi + num_plants)
Motor:        [plant_hi .. plant_hi + num_neurons)
Sense:        [motor_hi .. motor_hi + num_sense)
Dormant:      sentinel = total - 1
```

`TypeBands` gains `num_stomachs: u32` and `num_plants: u32`. The dormant sentinel shifts to
`num_types + num_brains + num_stomachs + num_plants + num_neurons + num_sense`.

The interaction matrix stays `(num_types + 2) × (num_types + 2)` for matter-matter rules. Stomach
and Plant do **not** get matrix rows; their forces are handled in dedicated branches in the force
pass (same pattern as cohesion / motor-actuation), because they interact with *all* matter colors
uniformly (or a designated food color) and with each other, not via per-color rules.

---

## 3. State encoding (11-float particle layout)

No new fields are added to `Particle` (keeps the WGSL stride / .pbz format stable). We repurpose
the non-authoritative spare floats (`goal_b`, `drive_target`, `drive_scale`, `drive_gain`) for
stomach/plant state. Matter particles of any color use these as inert zeros today, so no conflict.

### Stomach particle fields
| Float | Use |
|-------|-----|
| `x, y, vx, vy` | position / velocity (integrated normally) |
| `particle_type` | integer in stomach band |
| `control` | **hunger** ∈ [0, 1]. Starts at 0.5; decays toward 0 at rate `stomach_hunger_decay` per frame; set to 1.0 on eating. |
| `signal` | **satiety timer**: frames since last eat (float). Used by brain-adjacency boost decay. |
| `goal_b` | index of nearest food particle within `stomach_radius` (−1 if none). Updated each frame in the force pass (cheapest: just store the closest found during the neighbor scan). |
| `drive_target` | reserved (0) |
| `drive_scale` | **eat cooldown** in frames. After eating, set to `stomach_eat_cooldown`; decrements each frame; stomach can only eat when this is 0. |
| `drive_gain` | reserved (0) |

### Plant particle fields
| Float | Use |
|-------|-----|
| `x, y, vx, vy` | position / velocity (plants drift very slowly — see §5 friction override) |
| `particle_type` | integer in plant band |
| `control` | **stored food count** (float). Incremented when absorbing a food particle; decremented when releasing a seed. Capped at `plant_food_capacity`. |
| `signal` | **growth / health** ∈ [0, 1]. Slowly oscillates with stored-food level: `signal = stored / capacity`. Used for rendering and as a metric input if we later give plants needs. |
| `goal_b` | reserved (−1) |
| `drive_target` | **seed release timer**: frames until next seed is released. Set to `plant_seed_interval` after each release; decremented per frame. |
| `drive_scale` | reserved (0) |
| `drive_gain` | reserved (0) |

### Food "eaten" flag

Food is a matter color (config: `food_color: u32`, one of `0..num_types`). We track eaten status
in a **side array** `Vec<f32>` on `Sim` (length = number of food-colored particles, or simply the
full particle count with 0/1 values). Index by particle index. Value:
- `0.0` = alive / active
- `1.0` = eaten (inert: excluded from force scans, velocity zeroed, rendered dimmer)

A side array is preferred over repurposing a matter float because multiple matter colors coexist
and we want the flag to be O(1) lookup without scanning spare fields. The array is included in
`state_hash()` for determinism and serialized into the .pbz (a `u32 eaten_len` + `f32[eaten_len]`
block after the brain block, or folded into telemetry for simplicity).

---

## 4. Force model

All new forces are **weak** — an order of magnitude below matrix forces (which peak at ±1.0 ×
`force_factor`). They shape drift direction and clumping over hundreds of frames without overriding
the particle-life substrate.

### 4.1 General form

```
f = strength * falloff(dist / range)
```
where `falloff(t) = (1 - t)^2` for `t ∈ [0, 1]`, else 0. Quadratic gives a smooth ramp to zero at
the range boundary and a gentle pull at mid-range.

Direction: unit vector from source to target (attract) or target to source (repel), same as the
existing matrix force convention (positive = toward neighbor).

### 4.2 Stomach ↔ Food (mutual weak attraction)

| Parameter | Value | Notes |
|-----------|-------|-------|
| `stomach_food_range` | **50.0** | Slightly larger than `stomach_radius` (30) so food drifts in before it's close enough to eat. |
| `stomach_food_strength` | **0.08** | ~1/12 of a typical matrix peak. |

Applied **bidirectionally** in the force pass:
- When scanning a stomach particle and finding food within range: add attract vector to stomach.
- When scanning a food particle and finding a stomach within range: add attract vector to food.

Because both sides get the same magnitude, they close distance symmetrically. The food is lighter
(lower effective inertia via friction) so it moves more — consistent with "food drifts toward
stomach."

**Gate:** only applies when the food is **not** eaten (`eaten[i] == 0`).

### 4.3 Plant ↔ Food (food attracted to plants)

| Parameter | Value | Notes |
|-----------|-------|-------|
| `plant_food_range` | **60.0** | Larger than stomach range — plants are broader "gardens." |
| `plant_food_strength` | **0.05** | Weaker than stomach-food; plants gently collect, not aggressively pull. |

Applied to the **food particle only** (plants are quasi-static; see §5). When a food particle's
neighbor scan finds a plant within range:
```
f += 0.05 * (1 - dist/60)^2 * dir_toward_plant
```
Plants do not get an equal-and-opposite force (they're anchored by high friction + low mass
implicit in the model).

**Gate:** only for non-eaten food.

### 4.4 Plant ↔ Stomach (mutual repulsion, fast falloff)

| Parameter | Value | Notes |
|-----------|-------|-------|
| `plant_stomach_range` | **25.0** | Short range — they avoid immediate proximity but can coexist at mid-range. |
| `plant_stomach_strength` | **0.15** | Strong enough to counteract the indirect stomach→food→plant chain without dominating. |

Applied **bidirectionally**: both plant and stomach get a repulsion vector when within range.
Cubic falloff `(1 - t)^3` makes the force drop to near-zero well before the range boundary,
so the interaction feels like a sharp "bump" rather than a broad push:
```
f -= 0.15 * (1 - dist/25)^3 * dir_toward_other
```
(Negative sign = away from the other particle.)

At half range (dist=12.5) the force is already at 12.5% of peak; at 75% range it's 1.6%.
This keeps stomachs and plants from overlapping without creating a large exclusion zone.

### 4.5 Brain ↔ Stomach (attract + short-range repel)

Brains are drawn toward stomachs so they can reach adjacency range and benefit from the
nutritional effects (§7). But at very close range they repel to prevent overlap — a two-regime
force analogous to the matrix force's repulsive core + attractive tent.

| Parameter | Value | Notes |
|-----------|-------|-------|
| `brain_stomach_repel_range` | **12.0** | Inside this: hard repulsion (prevents overlap). |
| `brain_stomach_attract_range` | **55.0** | Beyond repel range, up to this: gentle attraction toward the stomach. |
| `brain_stomach_repel_strength` | **0.30** | Peak repulsive force at dist→0. Strong enough to firmly separate. |
| `brain_stomach_attract_strength` | **0.06** | Peak attractive force near the repel boundary; tapers to zero at attract range. Slightly weaker than stomach-food (0.08) so brains don't swarm stomachs as aggressively as food does. |

Force profile (bidirectional — both brain and stomach feel it):
```
let t_repel = dist / brain_stomach_repel_range;   // 12.0
let t_attr  = dist / brain_stomach_attract_range; // 55.0

if dist < brain_stomach_repel_range {
    // Linear ramp: -repel_strength at dist=0 → 0 at dist=repel_range.
    f = -brain_stomach_repel_strength * (1.0 - t_repel);
} else if dist < brain_stomach_attract_range {
    // Attractive tent: peaks just outside repel range, tapers to zero at attract range.
    let u = (dist - brain_stomach_repel_range) / (brain_stomach_attract_range - brain_stomach_repel_range); // 0..1
    f = brain_stomach_attract_strength * sin(u * PI);  // smooth bump, zero at both ends
}
// else: no force
```

The `sin(u·π)` shape gives a smooth attract that's zero at the repel boundary (no discontinuity)
and zero at the attract range. Peak attraction occurs at mid-range (~33 units from stomach).

**Why this helps:** brains that are far from any stomach get no pull. Brains in the 12–55 band
gently drift toward the nearest stomach, eventually entering the §7 adjacency zone (r=40). The
short-range repel ensures they orbit at ~15–25 units rather than sitting on top of the stomach,
which keeps multiple brains able to share one stomach's aura without collapsing into a pile.

### 4.6 Stomach ↔ Stomach, Plant ↔ Plant (soft self-repel)

| Parameter | Value |
|-----------|-------|
| `self_repel_range` | **12.0** |
| `self_repel_strength` | **0.15** |

Prevents exact overlap. Same quadratic falloff, repulsive, bidirectional. (Analogous to the existing
special-vs-special hard repel at dist < 8 in cohesion, but with a softer range.)

### 4.7 Force pass integration point

In `compute_forces`, after the existing matrix / cohesion / motor-actuation blocks, add:

```rust
// ---- Stomach forces -----------------------------------------------------------
if my_cat == Category::Stomach && e_on {
    // (a) attract food within stomach_food_range
    if q_cat == Category::Matter && q_type == food_color && eaten[q_idx] == 0.0 {
        let d = dist;
        if d < stomach_food_range {
            let t = d / stomach_food_range;
            let w = stomach_food_strength * (1.0 - t) * (1.0 - t);
            fx += rx / dist * w;  // toward food
            fy += ry / dist * w;
        }
    }
    // (b) repel plants within plant_stomach_range (cubic falloff, §4.4)
    if q_cat == Category::Plant {
        let d = dist;
        if d < plant_stomach_range {
            let t = d / plant_stomach_range;
            let w = plant_stomach_strength * (1.0 - t) * (1.0 - t) * (1.0 - t);
            fx -= rx / dist * w;  // away from plant
            fy -= ry / dist * w;
        }
    }
    // (c) self-repel other stomachs
    if q_cat == Category::Stomach && d < self_repel_range { /* repel */ }
}

// ---- Plant forces -------------------------------------------------------------
if my_cat == Category::Plant && e_on {
    // (a) repel stomachs (mirror of 4.4b)
    if q_cat == Category::Stomach && dist < plant_stomach_range { /* repel */ }
    // (b) self-repel other plants
    if q_cat == Category::Plant && dist < self_repel_range { /* repel */ }
}

// ---- Food particle: attracted by stomachs + plants ----------------------------
if is_matter && my_type == food_color && e_on && eaten[k] == 0.0 {
    // (a) toward nearest stomach within stomach_food_range
    if q_cat == Category::Stomach && dist < stomach_food_range { /* attract */ }
    // (b) toward nearest plant within plant_food_range
    if q_cat == Category::Plant && dist < plant_food_range { /* attract */ }
}

// ---- Brain ↔ Stomach: two-regime force (§4.5) --------------------------------
if is_brain && e_on && q_cat == Category::Stomach {
    let d = dist;
    if d < brain_stomach_repel_range {          // 12.0 — hard repel
        let t = d / brain_stomach_repel_range;
        let w = -brain_stomach_repel_strength * (1.0 - t);  // negative = away
        fx += rx / dist * w;
        fy += ry / dist * w;
    } else if d < brain_stomach_attract_range { // up to 55.0 — gentle attract
        let u = (d - brain_stomach_repel_range) / (brain_stomach_attract_range - brain_stomach_repel_range);
        let w = brain_stomach_attract_strength * (u * PI).sin(); // sin bump, zero at both ends
        fx += rx / dist * w;  // toward stomach
        fy += ry / dist * w;
    }
}
// Mirror: when scanning a stomach and finding a brain within range, apply the same force.
```

All of these are **additive** to the existing force accumulator (`fx`, `fy`), so they compose with
matrix forces, cohesion, and motor actuation without interference.

### 4.8 Range / grid implications

The spatial grid's `eff_max_radius` must include the new ranges:
```rust
let eff_max_radius = max_matrix_radius
    .max(cfg.urge_radius)
    .max(sense_radius)
    .max(stomach_food_range)        // 50
    .max(plant_food_range)         // 60
    .max(plant_stomach_range)      // 25
    .max(brain_stomach_attract_range); // 55
```
The max is now 60 (plant_food_range), unchanged from before. With `cell_subdivisions = 2`,
cellSize ≈ 30, and a ±2-cell scan covers ±60. No new grid logic needed.

---

## 5. Integration & drift behavior

### 5.1 Plant quasi-staticity

Plants should barely move (they're "roots"). Override their friction in `advance`:
```rust
let friction_eff = if p.type_u32() is plant {
    (1.0 - cfg.plant_friction_factor).powf(dt * 60.0)  // plant_friction_factor = 0.95 → very sticky
} else {
    self.friction  // normal 0.7^1 = 0.7 per frame
};
p.vx *= friction_eff;
p.vy *= friction_eff;
```
With `plant_friction_factor = 0.95`, a plant's velocity decays by 95% per frame — it creeps
at most a few units over thousands of frames from accumulated weak forces. This makes plants
stable anchors that food drifts toward.

Stomachs use normal friction (0.3) so they move freely to chase food.

### 5.2 Net drift picture

At equilibrium you expect:
- **Food** drifts in a slow spiral: pulled weakly toward the nearest stomach AND the nearest
  plant, with the matrix particle-life forces providing the dominant random walk. The result is
  food clustering near stomachs (to be eaten) and near plants (to be recycled).
- **Stomachs** wander toward food-rich regions (the mutual attract + their own mobility). They
  avoid plants via a sharp cubic-falloff repel (range 25) so they orbit around plant clusters
  without sitting on them — the bump is strong at contact but negligible beyond ~18 units.
- **Plants** stay roughly fixed, forming a sparse lattice. Food accumulates near them; stomachs
  forage in the gaps between plants where food is available but not yet "held."
- **Brains** are gently drawn toward nearby stomachs (attract band 12–55, sin-bump profile).
  They settle into a ring at ~15–25 units from each stomach — close enough for the §7 adjacency
  effects (r=40) to activate, far enough that the short-range repel (r<12) keeps them separated.
  Multiple brains can share one stomach's aura without collapsing. This creates visible "brain
  halos" around stomachs, which is also where the most active learning happens (food metrics
  are satisfied locally).
- The overall pattern: **plant nodes** (fixed), **stomach orbits** between them, **brain halos**
  around stomachs, **food clouds** filling the interstitial space, with slow large-scale drift
  from the matrix forces.

---

## 6. Eating & seeding mechanics

### 6.1 Stomach eating

Runs in a dedicated pass **after** `compute_forces` / `advance` (so positions are final for the
frame), before lifecycle. Called every frame when `stomachs_enabled`.

```
for each stomach s:
    if s.drive_scale > 0:          # cooldown active
        s.drive_scale -= 1
        continue
    if s.control < stomach_hunger_threshold:  # not hungry enough (default 0.3)
        continue
    find nearest non-eaten food within stomach_radius (30) of s:
        if found at index i:
            eaten[i] = 1.0
            particles[i].vx = 0
            particles[i].vy = 0
            s.control = 1.0          # full
            s.signal = 0.0           # reset satiety timer
            s.drive_scale = stomach_eat_cooldown  # e.g. 30 frames (0.5s)
```

**Hunger decay:** each frame, `s.control = max(0.0, s.control - stomach_hunger_decay)` where
`stomach_hunger_decay = 0.002` (full→empty in 500 frames ≈ 8 seconds). This means a stomach
can eat roughly every 30 frames (cooldown) if food is present, but its hunger gate prevents
rapid-fire eating when food is scarce.

**"Poop" / eaten state:** the food particle is not removed — it's marked inert. It:
- Excluded from all force scans (the `eaten[i] == 0` gate).
- Rendered at 20% opacity (dimmed).
- Can be "un-eaten" by a plant (see §6.2).

### 6.2 Plant seeding (un-consume)

Runs in the same post-advance pass, after stomachs.

```
for each plant p:
    # Absorb: take non-eaten food within plant_radius (40), up to capacity
    if p.control < plant_food_capacity and p.drive_target <= 0:  # not in release cooldown
        for food f within plant_radius of p, nearest first:
            if eaten[f] == 0.0 and p.control < capacity:
                # "absorb": mark held (use a second flag or just decrement free count)
                # For simplicity: mark eaten[f] = 2.0 (held-by-plant, distinct from 1.0 = eaten-by-stomach)
                eaten[f] = 2.0
                particles[f].vx = 0; particles[f].vy = 0
                p.control += 1.0
            if p.control >= capacity: break

    # Release: when seed timer fires, release one held food as a "seed" (reactivate)
    if p.drive_target > 0:
        p.drive_target -= 1
    if p.drive_target <= 0 and p.control > 0:
        find nearest particle with eaten == 2.0 within plant_radius:
            if found at index i:
                eaten[i] = 0.0          # un-consume: back to active food
                particles[i].vx = rng.gauss() * 1.0  # small kick so it drifts away
                particles[i].vy = rng.gauss() * 1.0
                p.control -= 1.0
                p.drive_target = plant_seed_interval  # e.g. 60 frames (1s)
```

**Key distinction in `eaten` values:**
- `0.0` = active food (participates in forces, can be eaten)
- `1.0` = eaten by stomach (inert, waiting for plant to recycle — but plants only take `2.0`…)

Wait — re-reading the spec: "plants make consumed food particles into seeds (take food particles
and unconsume them)." So plants should be able to take **eaten** food (value 1.0) and turn it
back into active food (0.0). Let me revise:

**Revised `eaten` values:**
- `0.0` = active
- `1.0` = eaten by stomach (inert)

**Plant absorbs from either state:** plants take food that is either active (0.0, nearby) OR
eaten (1.0, nearby). When they release, it becomes 0.0 again.

```
# Absorb phase:
for food f within plant_radius:
    if eaten[f] != 0.0:   # either eaten(1.0) or held — actually just 1.0 in this model
        mark as held (eaten[f] = 2.0 temporarily, or use a separate held_set)
        p.control += 1
# Release phase:
pop one held → eaten[i] = 0.0, small velocity kick
```

This gives the cycle: **stomach eats food → food goes inert → plant finds inert food nearby →
plant holds it → plant releases it as active seed → food is available again.**

The spatial coupling means plants recycle food *locally* — a stomach that eats near a plant will
have its waste quickly recycled, creating a local food regeneration zone. Stomachs far from any
plant deplete their local food supply permanently (on the timescale of the run).

### 6.3 Determinism

The eating/seeding pass iterates particles in index order (deterministic). "Nearest" is resolved
by squared-distance with a stable tiebreak (lower index wins). The RNG kicks for seed release
use the main `Rng` stream at a fixed point in the per-frame draw order (after drift/damage
draws, before any new draws). This preserves the determinism contract.

---

## 7. Brain mechanics: stomach adjacency effects

### 7.1 Detection

A brain is **stomach-adjacent** if any stomach particle is within `stomach_brain_radius` (default
**40.0**) of the brain particle. Computed in `brain::step` (which already iterates all particles
for metric counting) or as a pre-pass. The effect is **graded**: strength scales with
`(1 - dist / stomach_brain_radius)` for the nearest stomach.

### 7.2 Stomach as sensor (no new drive)

The stomach does **not** add a need, capture a sense neuron, or inject a synthetic urge into the
teach signal. Instead, it **modulates an already-owned sense neuron's signal**, making itself
visible to the brain through a channel that already exists.

#### Mechanism

When a brain is stomach-adjacent (within `stomach_brain_radius`), the stomach writes its hunger
level into one of the brain's owned sense neurons:

```rust
// In brain::step, after gathering x[j] from owned senses:
if stomach_adjacent {
    // Pick which owned sense to modulate (deterministic):
    //   1. Prefer the owned sense whose target color == food_color.
    //      (sense local s targets color s % num_types)
    //   2. If none targets food_color, use the owned sense with the lowest current signal
    //      (tiebreak: lowest local index).
    let sense_local = pick_stomach_channel(owned_sense_list, food_color, &x);
    if let Some(j) = sense_local {
        // Mix stomach hunger into that sense's contribution to x[j].
        // The stomach's "perception" is its hunger, not a spatial measurement:
        let stomach_signal = adjacency_strength * stomach_hunger;  // both in [0,1]
        x[j] = (x[j] * (1.0 - 0.7) + stomach_signal * 0.7);  // 70% stomach, 30% original
    }
}
```

#### Why this works without a new drive

The brain's learning loop is unchanged:
- **Inputs** `x[j]` come from owned senses (as always). One of them now carries a hunger signal
  instead of (or mixed with) a spatial measurement.
- **Metrics** are computed from matter counts near the brain (as always).
- **Teach** = mean error across needs (as always): `(setpoint − metric) / scale × gain`.
- **Delta rule** updates weights to reduce teach (as always).

The stomach never says "want food." It says, through sense channel j, "I am at level 0.8." The
brain's network must learn the correlation: *when this input is high AND my metric for color C
is low, I should push C-colored matter toward the stomach.* That correlation is discovered by the
delta rule over many frames — the same way any sense neuron teaches a brain about its world.

No genome mutation, no new fields, no explicit goal. The stomach is *perceived*, not *commanded*.

#### Which sense channel?

Sense neuron local index `s` targets color `s % num_types`. So:
- If the brain owns a sense with `s % num_types == food_color`, use it. The stomach's hunger
  overwrites that sense's spatial report — the brain "smells its own hunger" through the food
  channel.
- If no owned sense targets the food color, use the lowest-signal owned sense. The brain will
  learn to associate this channel with hunger and (over many frames) may develop a need whose
  target happens to be food_color — but that emerges from learning, not from us setting it.

#### Determinism

The pick is fully deterministic: iterate owned senses in local-index order, first match wins for
the food-color test; lowest-signal + lowest-index for the fallback. No RNG.

#### Tuning

| Parameter | Value | Notes |
|-----------|-------|-------|
| Mix weight (stomach fraction) | **0.7** | The stomach dominates the channel when adjacent; the original spatial signal is preserved at 30% so the brain doesn't lose all information from that sensor. |
| `adjacency_strength` | `(1 − dist/stomach_brain_radius)` | Graded: full effect at contact, zero at range boundary. |
| `stomach_hunger` | `s.control` ∈ [0,1] | The stomach's own hunger field (§3). Decays over time; spikes to 1 on eating. |

#### What the brain learns (emergent behavior)

Over hundreds of frames, the delta rule will:
1. Detect that sense channel j correlates with food scarcity (hunger high → food metric low).
2. Wire motor outputs so that when x[j] is high, the brain pushes food-colored matter toward
   the stomach region (because that's what reduces the teach error for any need targeting food).
3. If no need targets food_color, the brain may develop one: the setpoint for a random need will
   drift (via `mutate_needs`) until it lands on food_color, and then that need becomes "the eat
   drive" — learned, not assigned.

This last point is the key aesthetic: **the stomach doesn't give the brain a goal. It gives the
brain information, and the brain's existing learning machinery grows a goal out of that
information.** The drive emerges.

### 7.3 Neural damage repair

When stomach-adjacent (within `stomach_brain_radius`), damaged motor neurons owned by that brain
recover faster:

In `experiments::maybe_damage` (or a new `stomach_repair` pass):
```rust
for m in 0..num_motor:
    if damage_left[m] > 0:
        // Normal: decrement by 1 per frame.
        // With stomach adjacency for the owning brain:
        let owner = owners[num_sense + m];
        if owner != FREE && brain_is_stomach_adjacent(owner):
            damage_left[m] -= 2;  // heal twice as fast
        else {
            damage_left[m] -= 1;
        }
        if damage_left[m] == 0:
            health[m] = 1.0;
```

Additionally, a stomach within `stomach_brain_radius` of a brain **prevents new damage** to that
brain's motors (the `maybe_damage` roll is skipped for that brain's owned motors). This models
"nutritional protection."

### 7.4 Motor gain boost

When stomach-adjacent, the effective `brain_gain` for that brain's motor outputs is multiplied:

```rust
let eff_gain = elec.brain_gain * (1.0 + stomach_boost * adjacency_strength);
// stomach_boost = 0.5 → up to 50% more force from motors when well-fed
```

Applied in `compute_forces` where motor actuation is computed:
```rust
let drive = neuron_mods[n_local] * eff_gain;  // instead of elec.brain_gain
```

This requires passing a per-brain gain multiplier into the force pass. Cleanest: a `Vec<f32>`
of length `num_brains` (or `num_slots`) computed in `brain::step` and passed to `compute_forces`
as an additional slice.

### 7.5 Sensor sensitivity boost

When stomach-adjacent, the effective `sense_radius` for that brain's owned sense neurons is
increased:

```rust
let eff_sense_r = elec.sense_radius * (1.0 + sense_boost * adjacency_strength);
// sense_boost = 0.3 → up to 30% larger perception radius
```

Applied in the sense-perception block of `compute_forces`: use `eff_sense_r` instead of `s_r`
for owned senses of stomach-adjacent brains. Again requires a per-brain multiplier slice.

**Alternative (simpler, same effect):** boost the sense *signal* output:
```rust
out.signal = mix(p.signal, new_signal * (1.0 + 0.3 * adjacency), 0.25);
```
This makes senses report stronger signals without changing geometry. Less physically grounded but
cheaper to implement (no radius change in the scan).

### 7.6 Summary of brain effects from stomach adjacency

| Effect | Mechanism | Strength param | Range |
|--------|-----------|----------------|-------|
| Drive to eat | Bias teach signal toward food metric | `stomach_drive_weight = 0.3` | `stomach_brain_radius = 40` |
| Repair damage | Double heal rate + prevent new damage | (fixed 2×) | same |
| Motor gain boost | Multiply `brain_gain` by `(1 + 0.5 * adj)` | `stomach_boost = 0.5` | same |
| Sense sensitivity | Multiply sense signal by `(1 + 0.3 * adj)` | `sense_boost = 0.3` | same |

All effects are **continuous** (scale with proximity) and **reversible** (fade as stomach moves
away). No hysteresis needed.

---

## 8. Config additions

```rust
// In Config struct:
pub stomachs_enabled: bool,          // default true (if num_stomachs > 0)
pub num_stomachs: u32,              // default 8
pub num_plants: u32,               // default 6
pub food_color: u32,               // which matter color is "food"; default 0

// Stomach params:
pub stomach_radius: f32,           // eat range; default 30.0
pub stomach_hunger_threshold: f32, // min hunger to eat; default 0.3
pub stomach_hunger_decay: f32,     // per-frame decay; default 0.002
pub stomach_eat_cooldown: u32,    // frames between eats; default 30
pub stomach_food_range: f32,      // force range; default 50.0
pub stomach_food_strength: f32,   // force strength; default 0.08
pub stomach_brain_radius: f32,    // adjacency range for brain effects; default 40.0
pub stomach_boost: f32,           // motor gain boost fraction; default 0.5
pub sense_boost: f32,            // sense sensitivity boost fraction; default 0.3
pub stomach_drive_weight: f32,   // teach signal bias weight; default 0.3

// Plant params:
pub plant_radius: f32,           // absorb/release range; default 40.0
pub plant_food_capacity: f32,    // max stored food; default 5.0
pub plant_seed_interval: u32,    // frames between seed releases; default 60
pub plant_friction_factor: f32,  // per-frame velocity retention; default 0.95
pub plant_food_range: f32,      // force range for food attraction; default 60.0
pub plant_food_strength: f32,   // force strength; default 0.05

// Brain ↔ Stomach force (§4.5):
pub brain_stomach_repel_range: f32,    // short-range repel; default 12.0
pub brain_stomach_attract_range: f32,  // attract band outer edge; default 55.0
pub brain_stomach_repel_strength: f32, // peak repulsive force at dist→0; default 0.30
pub brain_stomach_attract_strength: f32, // peak attractive force (sin bump); default 0.06

// Shared:
pub plant_stomach_range: f32,    // repulsion range (cubic falloff); default 25.0
pub plant_stomach_strength: f32, // repulsion strength; default 0.15
pub self_repel_range: f32,      // same-category repel range; default 12.0
pub self_repel_strength: f32,   // same-category repel strength; default 0.15
```

---

## 9. Per-frame pipeline (modified)

```
 1. experiments::maybe_drift
 2. build type_to_idx
 3. brain::step  (forward + metrics + learning + stomach-adjacency effects)
 4. brain::mutate_needs
 5. experiments::maybe_damage  (+ stomach repair override)
 6. spatial build_grid
 7. physics::compute_forces  (+ stomach/plant/food force blocks)
 8. copy scratch → particles
 9. physics::advance  (+ plant friction override)
10. **stomach_plant::eat_and_seed**  (NEW: eating + seeding pass)
11. brain::capture (if due)
12. lifecycle::tick (if due)
13. sample
```

Step 10 is new. It reads final positions (post-advance) and mutates `eaten[]` + particle
velocities + stomach/plant state fields. It draws from the RNG for seed-release kicks (one
gauss2 per release event, in particle-index order for determinism).

---

## 10. Rendering

| Category | Color | Notes |
|----------|-------|-------|
| Food (active) | bright green (e.g., `#44ff44`) | the designated matter color rendered brighter than others |
| Food (eaten) | dim grey-green (`#223322`) | 20% opacity or darkened |
| Stomach | warm orange (`#ff8800`) | size = particle_size × 1.5 (slightly larger) |
| Plant | deep green (`#228822`) | size = particle_size × 2.0 (largest, anchor-like) |

In `render::render_rgba`, add cases for `Category::Stomach` and `Category::Plant`. Eaten food
can be detected by the side array (passed to render) or by checking if the matter particle's
velocity is zero AND its type is food_color (cheaper: just use the side array).

---

## 11. Data output changes

The .pbz format gains (after the existing brain block):
```
u32  num_stomachs_plants   # = num_stomachs + num_plants
f32  stomach_plant_state[num_stomachs_plants * 4]  # hunger/stored, timer, cooldown, reserved
u32  eaten_len            # = num_particles (or just food count)
f32  eaten_flags[eaten_len]  # 0=active, 1=eaten
```

Telemetry CSV gains columns:
- `food_active` (count of non-eaten food particles)
- `food_eaten` (count of eaten food particles)
- `stomach_adjacency_mean` (mean adjacency strength across alive brains)

---

## 12. Determinism checklist

- Eating pass: iterate stomachs in index order; "nearest food" by `(dist², index)` tiebreak.
- Seeding pass: iterate plants in index order; release from held set in index order.
- RNG draws: seed-release velocity kicks use `rng.gauss()` in a fixed position in the per-frame
  stream (after drift/damage, before any other new draws). Number of draws varies frame-to-frame
  (depends on how many seeds are released) — this is fine as long as the *condition* for drawing
  is deterministic (it is: plant state + positions).
- Stomach adjacency in `brain::step`: computed from positions (deterministic), no RNG.
- Force pass: all new forces are pure functions of positions + type + eaten flags. No RNG.
- `state_hash()` must include `eaten[]` and stomach/plant state fields.

---

## 13. Parameter tuning notes

The key tension is **timescale separation**:
- Matrix forces operate at the particle-life timescale (clumping, flocks, ~10s).
- Stomach eating operates at ~8s full-hunger cycle.
- Plant seeding operates at ~1s per seed.
- Brain learning operates at ~minutes (delta-rule with lr=0.01).

If `stomach_food_strength` is too high (>0.2), stomachs snap to food instantly and the drift
structure disappears. If too low (<0.03), stomachs never find food and hunger stays at zero.
The 0.05–0.1 band should give visible bias without domination.

Plant capacity (5) × seed interval (60 frames) means a plant can sustain ~5 food particles per
second of sim time. With 6 plants and 8 stomachs eating every 30 frames, the system is roughly
balanced: total consumption rate ≈ 8/30 ≈ 0.27 food/frame; total production rate ≈ 6×5/60 = 0.5
food/frame. Plants produce slightly faster than stomachs consume → slow food accumulation →
food clouds grow near plants over long runs. This is desirable: it creates persistent "garden"
zones that brains can learn to exploit.

---

## 14. Open questions / future extensions

- **Multiple food colors:** generalize `food_color` to a set (e.g., stomachs have a preferred
  color in their genome, like brain needs). This would let different stomachs specialize.
- **Stomach death:** if hunger stays at 0 for > N frames, the stomach dies (removed from sim,
  its type relabeled to dormant). Mirrors brain death lifecycle.
- **Plant growth:** plants could split when `signal` (growth) exceeds a threshold, creating new
  plants from the clone pool. This would make the plant lattice dynamic.
- **Waste particles:** instead of just marking food inert, stomachs could emit a different-color
  "waste" matter particle that plants convert back to food. This adds a second matter color to
  the cycle and richer spatial dynamics.
- **Stomach-brain symbiosis scoring:** track a per-brain "nutrition score" (integral of adjacency
  over time) as an additional lifecycle metric — well-nourished brains live longer / clone more
  readily.
