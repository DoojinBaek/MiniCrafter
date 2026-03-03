"""MiniCrafter compositional dataset generator with explicit leak checks.

Outputs (compatible with existing training scripts):
  - train.pkl
  - id_test_raw.pkl
  - ood_test_raw.pkl
  - id_test_paired.pkl
  - ood_test_paired.pkl
  - statistics.json

Each raw observation item has:
  {
    'before': np.ndarray[63, 14],
    'after': np.ndarray[63, 14],
    'intermediate_states': List[np.ndarray[63, 14]],  # prefix states after each primitive
    'composition': tuple[str, ...],
    'length': int,
  }
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import mini_crafter


MATERIAL_TO_IDX = {
    "water": 0,
    "grass": 1,
    "stone": 2,
    "path": 3,
    "sand": 4,
    "tree": 5,
    "coal": 6,
    "iron": 7,
    "diamond": 8,
}

DIR_TO_AGENT_CH = {
    (0, -1): 10,  # up
    (0, 1): 11,   # down
    (-1, 0): 12,  # left
    (1, 0): 13,   # right
}

AGENT_CH_TO_DIR = {
    10: (0, -1),  # up
    11: (0, 1),   # down
    12: (-1, 0),  # left
    13: (1, 0),   # right
}

MOVE_ACTION_TO_DIR = {
    "move_left": (-1, 0),
    "move_right": (1, 0),
    "move_up": (0, -1),
    "move_down": (0, 1),
}

ACTION_NAMES = [
    "move_left",
    "move_right",
    "move_up",
    "move_down",
    "collect_tree",
    "collect_stone",
    "collect_coal",
    "collect_iron",
    "collect_diamond",
]

WALKABLE_MATERIAL_IDS = {
    MATERIAL_TO_IDX["grass"],
    MATERIAL_TO_IDX["path"],
    MATERIAL_TO_IDX["sand"],
}

COLLECT_TARGET_TO_LEAF = {
    MATERIAL_TO_IDX["tree"]: MATERIAL_TO_IDX["grass"],
    MATERIAL_TO_IDX["stone"]: MATERIAL_TO_IDX["path"],
    MATERIAL_TO_IDX["coal"]: MATERIAL_TO_IDX["path"],
    MATERIAL_TO_IDX["iron"]: MATERIAL_TO_IDX["path"],
    MATERIAL_TO_IDX["diamond"]: MATERIAL_TO_IDX["path"],
}

COLLECT_ACTION_TO_TARGET = {
    "collect_tree": MATERIAL_TO_IDX["tree"],
    "collect_stone": MATERIAL_TO_IDX["stone"],
    "collect_coal": MATERIAL_TO_IDX["coal"],
    "collect_iron": MATERIAL_TO_IDX["iron"],
    "collect_diamond": MATERIAL_TO_IDX["diamond"],
}

MOVEMENT_ANCHORS = {
    ("move_left", "move_left"),
    ("move_right", "move_right"),
    ("move_up", "move_up"),
    ("move_down", "move_down"),
}

COLLECT_ANCHORS = {
    ("collect_tree",),
    ("collect_stone",),
    ("collect_coal",),
    ("collect_iron",),
    ("collect_diamond",),
}

SINGLETON_PRIMITIVE_ANCHORS = {(a,) for a in ACTION_NAMES}


@dataclass
class Transition:
    before: np.ndarray
    action: str
    after: np.ndarray
    episode_id: int
    step_id: int


def parse_length_dist(raw: str) -> Tuple[List[int], List[float]]:
    pairs = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":")
        length = int(k)
        prob = float(v)
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        if prob < 0:
            raise ValueError(f"probability must be >= 0, got {prob}")
        pairs.append((length, prob))
    if not pairs:
        raise ValueError("empty length distribution")
    lengths = [k for k, _ in pairs]
    probs = np.array([v for _, v in pairs], dtype=np.float64)
    probs = probs / probs.sum()
    return lengths, probs.tolist()


def encode_state(env: mini_crafter.Env) -> np.ndarray:
    """Return one-hot symbolic state with shape (63, 14)."""
    width, height = env._world.area
    if (width, height) != (9, 7):
        raise ValueError(f"Expected MDP map (9, 7), got {(width, height)}")

    state = np.zeros((width * height, 14), dtype=np.float32)

    # Material one-hot (channels 0..8)
    for x in range(width):
        for y in range(height):
            material, _ = env._world[(x, y)]
            mat_idx = MATERIAL_TO_IDX.get(material)
            if mat_idx is None:
                # Unused material should not happen in simplified env.
                continue
            cell_idx = x * height + y
            state[cell_idx, mat_idx] = 1.0

    # Agent one-hot (channels 9..13)
    state[:, 9] = 1.0  # no_agent
    px, py = env._player.pos
    player_idx = px * height + py
    state[player_idx, 9] = 0.0
    facing_ch = DIR_TO_AGENT_CH.get(tuple(env._player.facing), 10)
    state[player_idx, facing_ch] = 1.0
    return state


def _decode_symbolic_state(state: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """Decode (63, 14) symbolic state into (materials[9,7], player_pos, facing_dir)."""
    if state.shape != (63, 14):
        raise ValueError(f"Expected state shape (63, 14), got {state.shape}")

    height = 7
    width = 9

    mat_ids = state[:, :9].argmax(axis=1).astype(np.int64).reshape(width, height)

    player_idx = np.where(state[:, 9] < 0.5)[0]
    if len(player_idx) != 1:
        # Fallback: infer from directional channels if no_agent channel is noisy.
        player_idx = np.where(state[:, 10:14].sum(axis=1) > 0.5)[0]
    if len(player_idx) != 1:
        raise ValueError("Could not infer a unique player position from symbolic state.")

    p = int(player_idx[0])
    px, py = p // height, p % height

    facing_ch = int(state[p, 10:14].argmax()) + 10
    facing = AGENT_CH_TO_DIR.get(facing_ch, (0, -1))

    return mat_ids, (px, py), facing


def _encode_symbolic_state(material_ids: np.ndarray, player_pos: Tuple[int, int], facing: Tuple[int, int]) -> np.ndarray:
    """Encode (materials[9,7], player_pos, facing_dir) into (63, 14) symbolic state."""
    width, height = material_ids.shape
    if (width, height) != (9, 7):
        raise ValueError(f"Expected material_ids shape (9, 7), got {(width, height)}")

    state = np.zeros((width * height, 14), dtype=np.float32)
    for x in range(width):
        for y in range(height):
            idx = x * height + y
            state[idx, int(material_ids[x, y])] = 1.0

    state[:, 9] = 1.0
    px, py = player_pos
    pidx = px * height + py
    state[pidx, 9] = 0.0
    state[pidx, DIR_TO_AGENT_CH[facing]] = 1.0
    return state


def simulate_symbolic_action(before: np.ndarray, action: str) -> np.ndarray:
    """Deterministically apply one MiniCrafter primitive action in symbolic state space."""
    materials, (px, py), facing = _decode_symbolic_state(before)
    next_materials = materials.copy()
    next_pos = (px, py)
    next_facing = facing

    if action in MOVE_ACTION_TO_DIR:
        dx, dy = MOVE_ACTION_TO_DIR[action]
        next_facing = (dx, dy)
        tx, ty = px + dx, py + dy
        if 0 <= tx < 9 and 0 <= ty < 7:
            if int(next_materials[tx, ty]) in WALKABLE_MATERIAL_IDS:
                next_pos = (tx, ty)
    elif action in COLLECT_ACTION_TO_TARGET:
        dx, dy = facing
        tx, ty = px + dx, py + dy
        if 0 <= tx < 9 and 0 <= ty < 7:
            target = int(next_materials[tx, ty])
            expected = COLLECT_ACTION_TO_TARGET[action]
            if target == expected:
                next_materials[tx, ty] = COLLECT_TARGET_TO_LEAF[target]
    else:
        raise ValueError(f"Unknown action: {action}")

    return _encode_symbolic_state(next_materials, next_pos, next_facing)


def choose_action(env: mini_crafter.Env, rng: np.random.Generator, collect_bias: float, move_bias: float) -> int:
    """Sample actions with a small heuristic to improve collect coverage."""
    action_names = env.action_names
    move_actions = [i for i, n in enumerate(action_names) if n.startswith("move_")]
    collect_actions = {n[len("collect_"):]: i for i, n in enumerate(action_names) if n.startswith("collect_")}

    # If a collectible resource is right in front of the agent, often attempt collect.
    tx = env._player.pos[0] + env._player.facing[0]
    ty = env._player.pos[1] + env._player.facing[1]
    front_material, _ = env._world[(tx, ty)]

    if front_material in collect_actions and rng.random() < collect_bias:
        return collect_actions[front_material]
    if rng.random() < move_bias:
        return int(rng.choice(move_actions))
    return int(rng.integers(0, env.action_space.n))


def collect_episode(env: mini_crafter.Env, episode_id: int, max_steps: int, rng: np.random.Generator, collect_bias: float, move_bias: float) -> List[Transition]:
    transitions: List[Transition] = []
    state = encode_state(env)
    for step_id in range(max_steps):
        action_idx = choose_action(env, rng=rng, collect_bias=collect_bias, move_bias=move_bias)
        action_name = env.action_names[action_idx]
        _, _, done, _ = env.step(action_idx)
        next_state = encode_state(env)

        if not np.array_equal(state, next_state):
            transitions.append(
                Transition(
                    before=state.copy(),
                    action=action_name,
                    after=next_state.copy(),
                    episode_id=episode_id,
                    step_id=step_id,
                )
            )
        state = next_state
        if done:
            break
    return transitions


def sample_non_overlapping_observations(
    transitions: Sequence[Transition],
    lengths: Sequence[int],
    probs: Sequence[float],
    rng: np.random.Generator,
) -> List[dict]:
    obs: List[dict] = []
    ptr = 0
    while ptr < len(transitions):
        length = int(rng.choice(lengths, p=probs))
        end = min(ptr + length, len(transitions))
        if end <= ptr:
            break
        chunk = transitions[ptr:end]
        before = chunk[0].before
        after = chunk[-1].after
        intermediate_states = [t.after.copy() for t in chunk]
        composition = tuple(t.action for t in chunk)
        if not np.array_equal(before, after):
            obs.append(
                {
                    "before": before,
                    "after": after,
                    "intermediate_states": intermediate_states,
                    "composition": composition,
                    "length": len(chunk),
                    "_episode_id": chunk[0].episode_id,
                }
            )
        ptr = end
    return obs


def sample_counterfactual_observations(
    transitions: Sequence[Transition],
    rng: np.random.Generator,
    lengths: Sequence[int],
    probs: Sequence[float],
    counterfactual_per_step: int,
    counterfactual_step_prob: float,
) -> List[dict]:
    """Create additional counterfactual branch observations from the same before-state.

    Counterfactual branch length is sampled from the same `length_dist` used for base
    non-overlapping sampling, so generated branches are not restricted to length 1.
    """
    if counterfactual_per_step <= 0 or counterfactual_step_prob <= 0.0:
        return []

    obs: List[dict] = []
    valid_lengths = [int(x) for x in lengths if int(x) > 0]
    if not valid_lengths:
        return []

    for t in transitions:
        if rng.random() > counterfactual_step_prob:
            continue

        picked = 0
        tries = 0
        max_tries = max(8, counterfactual_per_step * 8)
        local_seen = set()
        while picked < counterfactual_per_step and tries < max_tries:
            tries += 1
            target_len = int(rng.choice(valid_lengths, p=probs))
            curr = t.before.copy()
            composition: List[str] = []
            intermediate_states: List[np.ndarray] = []
            success = True

            for step in range(target_len):
                if step == 0:
                    actions = [a for a in ACTION_NAMES if a != t.action]
                else:
                    actions = list(ACTION_NAMES)
                rng.shuffle(actions)

                step_success = False
                for action in actions:
                    nxt = simulate_symbolic_action(curr, action)
                    if np.array_equal(nxt, curr):
                        continue
                    composition.append(action)
                    intermediate_states.append(nxt.copy())
                    curr = nxt
                    step_success = True
                    break
                if not step_success:
                    success = False
                    break

            if not success or not intermediate_states:
                continue

            after = intermediate_states[-1]
            if np.array_equal(after, t.before):
                continue
            if target_len == 1 and np.array_equal(after, t.after):
                continue

            comp_tuple = tuple(composition)
            key = (comp_tuple, hash_state(after))
            if key in local_seen:
                continue
            local_seen.add(key)

            obs.append(
                {
                    "before": t.before,
                    "after": after,
                    "intermediate_states": intermediate_states,
                    "composition": comp_tuple,
                    "length": target_len,
                    "_episode_id": t.episode_id,
                }
            )
            picked += 1
    return obs


def observation_fingerprint(item: dict) -> str:
    h = hashlib.sha1()
    h.update(item["before"].astype(np.uint8).tobytes())
    h.update(item["after"].astype(np.uint8).tobytes())
    h.update("|".join(item["composition"]).encode("utf-8"))
    h.update(str(item["length"]).encode("utf-8"))
    return h.hexdigest()


def deduplicate_observations(observations: Iterable[dict]) -> Tuple[List[dict], int]:
    seen = set()
    unique = []
    dup = 0
    for item in observations:
        fp = observation_fingerprint(item)
        if fp in seen:
            dup += 1
            continue
        seen.add(fp)
        unique.append(item)
    return unique, dup


def split_compositions(observations: Sequence[dict], alpha: float, rng: np.random.Generator) -> Tuple[set, set]:
    all_comps = sorted({o["composition"] for o in observations})
    anchors = MOVEMENT_ANCHORS | COLLECT_ANCHORS | SINGLETON_PRIMITIVE_ANCHORS
    anchor_present = set(all_comps) & anchors
    non_anchor = [c for c in all_comps if c not in anchors]
    rng.shuffle(non_anchor)
    n_train_non_anchor = int(round(len(non_anchor) * alpha))
    train_non_anchor = set(non_anchor[:n_train_non_anchor])
    train_comps = anchor_present | train_non_anchor
    ood_comps = set(all_comps) - train_comps
    return train_comps, ood_comps


def split_train_id_ood(
    observations: Sequence[dict],
    train_comps: set,
    ood_comps: set,
    id_ratio: float,
    rng: np.random.Generator,
) -> Tuple[List[dict], List[dict], List[dict]]:
    by_comp: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for o in observations:
        by_comp[o["composition"]].append(o)

    train_raw: List[dict] = []
    id_raw: List[dict] = []
    ood_raw: List[dict] = []

    for comp, comp_obs in by_comp.items():
        if comp in train_comps:
            by_episode: Dict[int, List[dict]] = defaultdict(list)
            for o in comp_obs:
                by_episode[o["_episode_id"]].append(o)
            ep_ids = list(by_episode.keys())
            rng.shuffle(ep_ids)
            n_id_eps = int(round(len(ep_ids) * id_ratio))
            if len(ep_ids) > 1:
                n_id_eps = max(1, min(n_id_eps, len(ep_ids) - 1))
            else:
                n_id_eps = 0
            id_eps = set(ep_ids[:n_id_eps])
            for ep_id, items in by_episode.items():
                if ep_id in id_eps:
                    id_raw.extend(items)
                else:
                    train_raw.extend(items)
        elif comp in ood_comps:
            ood_raw.extend(comp_obs)

    return train_raw, id_raw, ood_raw


def strip_internal_keys(items: Sequence[dict]) -> List[dict]:
    clean = []
    for x in items:
        clean.append(
            {
                "before": x["before"],
                "after": x["after"],
                "intermediate_states": x["intermediate_states"],
                "composition": x["composition"],
                "length": x["length"],
            }
        )
    return clean


def make_pairs(raw_items: Sequence[dict], rng: np.random.Generator) -> List[dict]:
    groups: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for item in raw_items:
        groups[item["composition"]].append(item)
    pairs: List[dict] = []
    for comp, items in groups.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        for i in range(0, len(shuffled) - 1, 2):
            pairs.append({"composition": comp, "obs1": shuffled[i], "obs2": shuffled[i + 1]})
    return pairs


def hash_state(x: np.ndarray) -> str:
    return hashlib.sha1(x.astype(np.uint8).tobytes()).hexdigest()


def hash_transition_item(item: dict) -> str:
    return observation_fingerprint(item)


def overlap_count(a: Sequence[dict], b: Sequence[dict], key_fn) -> int:
    sa = {key_fn(x) for x in a}
    sb = {key_fn(x) for x in b}
    return len(sa & sb)


def em_copy_rate(items: Sequence[dict]) -> float:
    if not items:
        return 0.0
    exact = sum(np.array_equal(x["before"], x["after"]) for x in items)
    return exact / len(items)


def length_hist(items: Sequence[dict]) -> Dict[str, int]:
    hist = defaultdict(int)
    for x in items:
        hist[str(int(x["length"]))] += 1
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))


def comp_hist(items: Sequence[dict]) -> Dict[str, int]:
    hist = defaultdict(int)
    for x in items:
        hist[str(x["composition"])] += 1
    return dict(sorted(hist.items(), key=lambda kv: kv[0]))


def save_pickle(path: Path, data: object) -> None:
    with path.open("wb") as f:
        pickle.dump(data, f)


def generate_data(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    lengths, probs = parse_length_dist(args.length_dist)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MiniCrafter Compositional Data Generation (rebuild)")
    print("=" * 72)
    print(f"episodes={args.num_episodes}, max_steps={args.max_steps}, alpha={args.alpha}, id_ratio={args.id_ratio}")
    print(f"length_dist={dict(zip(lengths, probs))}, seed={args.seed}")
    print(f"output_dir={output_dir}")
    print("=" * 72)

    # 1) Collect and sample observations.
    all_obs: List[dict] = []
    total_counterfactual_obs = 0
    total_counterfactual_pruned = 0
    episode_obs_count = []
    for ep in range(args.num_episodes):
        env = mini_crafter.Env(mode="mdp", peaceful=args.peaceful, seed=args.seed + ep)
        env.reset()
        transitions = collect_episode(
            env=env,
            episode_id=ep,
            max_steps=args.max_steps,
            rng=rng,
            collect_bias=args.collect_bias,
            move_bias=args.move_bias,
        )
        base_obs = sample_non_overlapping_observations(transitions, lengths=lengths, probs=probs, rng=rng)
        cf_obs = sample_counterfactual_observations(
            transitions=transitions,
            rng=rng,
            lengths=lengths,
            probs=probs,
            counterfactual_per_step=args.counterfactual_per_step,
            counterfactual_step_prob=args.counterfactual_step_prob,
        )
        # Keep counterfactual branches from dominating length distribution.
        max_cf = int(args.counterfactual_max_ratio * max(1, len(base_obs)))
        if len(cf_obs) > max_cf:
            rng.shuffle(cf_obs)
            total_counterfactual_pruned += len(cf_obs) - max_cf
            cf_obs = cf_obs[:max_cf]

        total_counterfactual_obs += len(cf_obs)
        obs = base_obs + cf_obs
        all_obs.extend(obs)
        episode_obs_count.append(len(obs))
        if (ep + 1) % 50 == 0:
            print(f"[collect] {ep + 1}/{args.num_episodes} episodes, obs={len(all_obs)}")

    unique_obs, dropped_duplicates = deduplicate_observations(all_obs)
    print(
        f"[collect] raw_obs={len(all_obs)}, unique_obs={len(unique_obs)}, dedup_dropped={dropped_duplicates}, "
        f"counterfactual_added={total_counterfactual_obs}, counterfactual_pruned={total_counterfactual_pruned}"
    )

    # 2) Composition split.
    train_comps, ood_comps = split_compositions(unique_obs, alpha=args.alpha, rng=rng)
    train_raw, id_raw, ood_raw = split_train_id_ood(
        observations=unique_obs,
        train_comps=train_comps,
        ood_comps=ood_comps,
        id_ratio=args.id_ratio,
        rng=rng,
    )

    # 3) Final format + pairing.
    train_clean = strip_internal_keys(train_raw)
    id_raw_clean = strip_internal_keys(id_raw)
    ood_raw_clean = strip_internal_keys(ood_raw)
    id_paired = make_pairs(id_raw_clean, rng=rng)
    ood_paired = make_pairs(ood_raw_clean, rng=rng)

    # 4) Leakage audit.
    overlap_train_id_trans = overlap_count(train_clean, id_raw_clean, hash_transition_item)
    overlap_train_ood_trans = overlap_count(train_clean, ood_raw_clean, hash_transition_item)
    overlap_id_ood_trans = overlap_count(id_raw_clean, ood_raw_clean, hash_transition_item)
    overlap_train_id_before = len({hash_state(x["before"]) for x in train_clean} & {hash_state(x["before"]) for x in id_raw_clean})
    overlap_train_ood_before = len({hash_state(x["before"]) for x in train_clean} & {hash_state(x["before"]) for x in ood_raw_clean})

    # 5) Save.
    save_pickle(output_dir / "train.pkl", train_clean)
    save_pickle(output_dir / "id_test_raw.pkl", id_raw_clean)
    save_pickle(output_dir / "ood_test_raw.pkl", ood_raw_clean)
    save_pickle(output_dir / "id_test_paired.pkl", id_paired)
    save_pickle(output_dir / "ood_test_paired.pkl", ood_paired)

    stats = {
        "args": vars(args),
        "counts": {
            "episodes": args.num_episodes,
            "raw_observations_before_dedup": len(all_obs),
            "observations_after_dedup": len(unique_obs),
            "dedup_dropped": dropped_duplicates,
            "counterfactual_added": total_counterfactual_obs,
            "counterfactual_pruned": total_counterfactual_pruned,
            "train_raw": len(train_clean),
            "id_test_raw": len(id_raw_clean),
            "ood_test_raw": len(ood_raw_clean),
            "id_test_paired": len(id_paired),
            "ood_test_paired": len(ood_paired),
            "train_compositions": len(train_comps),
            "ood_compositions": len(ood_comps),
        },
        "composition_sets": {
            "train_compositions": [str(c) for c in sorted(train_comps)],
            "ood_compositions": [str(c) for c in sorted(ood_comps)],
        },
        "composition_histograms": {
            "train_raw": comp_hist(train_clean),
            "id_test_raw": comp_hist(id_raw_clean),
            "ood_test_raw": comp_hist(ood_raw_clean),
        },
        "length_histograms": {
            "train_raw": length_hist(train_clean),
            "id_test_raw": length_hist(id_raw_clean),
            "ood_test_raw": length_hist(ood_raw_clean),
        },
        "sanity": {
            "exact_copy_rate_train": em_copy_rate(train_clean),
            "exact_copy_rate_id_test": em_copy_rate(id_raw_clean),
            "exact_copy_rate_ood_test": em_copy_rate(ood_raw_clean),
        },
        "leakage_audit": {
            "transition_overlap_train_id": overlap_train_id_trans,
            "transition_overlap_train_ood": overlap_train_ood_trans,
            "transition_overlap_id_ood": overlap_id_ood_trans,
            "before_state_overlap_train_id": overlap_train_id_before,
            "before_state_overlap_train_ood": overlap_train_ood_before,
        },
        "episode_observations": {
            "mean": float(np.mean(episode_obs_count)) if episode_obs_count else 0.0,
            "min": int(np.min(episode_obs_count)) if episode_obs_count else 0,
            "max": int(np.max(episode_obs_count)) if episode_obs_count else 0,
        },
    }
    with (output_dir / "statistics.json").open("w") as f:
        json.dump(stats, f, indent=2)

    print("-" * 72)
    print(f"train.pkl: {len(train_clean)}")
    print(f"id_test_raw.pkl: {len(id_raw_clean)}")
    print(f"ood_test_raw.pkl: {len(ood_raw_clean)}")
    print(f"id_test_paired.pkl: {len(id_paired)}")
    print(f"ood_test_paired.pkl: {len(ood_paired)}")
    print(f"leakage transitions (train-id/train-ood/id-ood): "
          f"{overlap_train_id_trans}/{overlap_train_ood_trans}/{overlap_id_ood_trans}")
    print("=" * 72)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate compositional data for MiniCrafter")
    p.add_argument("--num_episodes", type=int, default=5000)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.33, help="fraction of non-anchor compositions in train")
    p.add_argument("--id_ratio", type=float, default=0.2, help="ID-test ratio within train compositions")
    p.add_argument("--length_dist", type=str, default="1:0.5,2:0.5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--peaceful", dest="peaceful", action="store_true")
    p.add_argument("--hostile", dest="peaceful", action="store_false")
    p.set_defaults(peaceful=True)
    p.add_argument("--collect_bias", type=float, default=0.8, help="probability of collect when collectible tile is in front")
    p.add_argument("--move_bias", type=float, default=0.8, help="probability of sampling move action")
    p.add_argument(
        "--counterfactual_per_step",
        type=int,
        default=1,
        help="number of alternative branches to sample per transition state",
    )
    p.add_argument(
        "--counterfactual_step_prob",
        type=float,
        default=0.5,
        help="probability of adding counterfactual branches for each transition state",
    )
    p.add_argument(
        "--counterfactual_max_ratio",
        type=float,
        default=0.5,
        help="max ratio of counterfactual samples relative to base trajectory observations per episode",
    )
    p.add_argument("--output_dir", type=str, default="data/crafter_compositional")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    generate_data(args)
