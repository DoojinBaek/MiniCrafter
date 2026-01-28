"""
Generate compositional training data for MiniCrafter Neural Programmer.

This script generates EXHAUSTIVE transitions from each map:
- For each map, try ALL possible length-1 and length-2 action sequences
- From multiple random starting positions for diversity

Usage:
    python generate_compositional_data.py \\
        --num_maps 1000 \\
        --num_start_positions 5 \\
        --alpha 0.33 \\
        --output_dir data/crafter_exhaustive
"""

import argparse
import pickle
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import mini_crafter


def get_unified_state(env):
    """
    Get unified state representation (63, 14) for MDP mode.

    Returns:
        np.array: (63, 14) state tensor
            - 63 cells = 9 (width) × 7 (height)
            - 14 channels:
                - [0-8]: Cell types (water, grass, stone, path, sand, tree, coal, iron, diamond)
                - [9-13]: Agent direction (no_agent, up, down, left, right)
    """
    # Get player position and direction
    player_pos = env._player.pos  # (x, y)
    player_facing = env._player.facing  # (dx, dy)

    # Create unified state
    width, height = env._world.area
    num_cells = width * height
    num_materials = 9  # water, grass, stone, path, sand, tree, coal, iron, diamond
    num_agent_channels = 5  # no_agent, up, down, left, right

    state = np.zeros((num_cells, num_materials + num_agent_channels), dtype=np.float32)

    # Fill cell types (one-hot)
    material_to_idx = {
        'water': 0, 'grass': 1, 'stone': 2, 'path': 3, 'sand': 4,
        'tree': 5, 'coal': 6, 'iron': 7, 'diamond': 8
    }

    for x in range(width):
        for y in range(height):
            cell_idx = x * height + y
            material, _ = env._world[(x, y)]
            if material in material_to_idx:
                mat_idx = material_to_idx[material]
                state[cell_idx, mat_idx] = 1.0

    # Fill agent direction (one-hot)
    dir_to_idx = {
        (0, -1): 10,  # up -> channel 10
        (0, 1): 11,   # down -> channel 11
        (-1, 0): 12,  # left -> channel 12
        (1, 0): 13,   # right -> channel 13
    }

    for x in range(width):
        for y in range(height):
            cell_idx = x * height + y
            if x == player_pos[0] and y == player_pos[1]:
                dir_idx = dir_to_idx.get(tuple(player_facing), 10)
                state[cell_idx, dir_idx] = 1.0
            else:
                state[cell_idx, 9] = 1.0

    return state


def generate_exhaustive_transitions(seed, num_start_positions=5):
    """
    For a given map seed, generate ALL possible length-1 and length-2 transitions
    from multiple random starting positions.

    Uses save_state/restore_state for fast resets (avoids recreating Env objects).

    Args:
        seed: Map seed
        num_start_positions: Number of different start positions to try per map

    Returns:
        List of transitions with (before, after, composition, length)
    """
    transitions = []

    # Create env and map ONCE
    env = mini_crafter.Env(mode='mdp', peaceful=True, seed=seed)
    env.reset()

    # Save initial map state for fast restoration
    initial_state = env.save_state()

    # Collect random walkable positions
    start_positions = []
    for _ in range(num_start_positions):
        pos = env.get_random_walkable_position()
        start_positions.append(pos)

    num_actions = env.action_space.n  # Should be 9
    action_names = env.action_names

    for start_pos in start_positions:
        # ===== Length-1 transitions =====
        for action_idx in range(num_actions):
            # Fast reset using restore_state
            env.restore_state(initial_state, start_pos=start_pos)

            before_state = get_unified_state(env)

            # Execute action
            env.step(action_idx)
            after_state = get_unified_state(env)

            # Store if state changed
            if not np.array_equal(before_state, after_state):
                transitions.append({
                    'before': before_state,
                    'after': after_state,
                    'composition': (action_names[action_idx],),
                    'length': 1
                })

        # ===== Length-2 transitions =====
        for a1 in range(num_actions):
            for a2 in range(num_actions):
                # Fast reset using restore_state
                env.restore_state(initial_state, start_pos=start_pos)

                before_state = get_unified_state(env)

                # Execute first action
                env.step(a1)
                intermediate_state = get_unified_state(env)

                # Skip if first action had no effect
                if np.array_equal(before_state, intermediate_state):
                    continue

                # Execute second action
                env.step(a2)
                after_state = get_unified_state(env)

                # Skip if second action had no effect
                if np.array_equal(intermediate_state, after_state):
                    continue

                # Skip if it ended up the same as the start
                if np.array_equal(before_state, after_state):
                    continue

                # Store transition (both actions had effect)
                transitions.append({
                    'before': before_state,
                    'after': after_state,
                    'composition': (action_names[a1], action_names[a2]),
                    'length': 2
                })

    return transitions


def aggregate_by_composition(all_observations):
    """
    Group observations by their composition.

    Returns:
        Dict mapping composition_tuple -> list of observations
    """
    composition_dict = defaultdict(list)

    for obs in all_observations:
        comp = obs['composition']
        composition_dict[comp].append(obs)

    return composition_dict


def create_paired_test_data(observations, random_seed=42):
    """
    Create paired test data for transferability evaluation.

    Groups observations by composition and creates pairs of 2 observations each.
    """
    np.random.seed(random_seed)

    composition_groups = defaultdict(list)
    for obs in observations:
        composition_groups[obs['composition']].append(obs)

    paired_data = []
    for comp, obs_list in composition_groups.items():
        np.random.shuffle(obs_list)
        num_pairs = len(obs_list) // 2
        for i in range(num_pairs):
            pair = (obs_list[2*i], obs_list[2*i + 1])
            paired_data.append({
                'composition': comp,
                'obs1': pair[0],
                'obs2': pair[1]
            })

    return paired_data


def split_by_composition(all_observations, alpha=0.33, random_seed=42,
                         train_ratio=0.7, id_test_ratio=0.1):
    """
    Split observations into train/ID-test/OOD-test based on composition.

    Args:
        all_observations: List of observation dicts
        alpha: Fraction of non-anchor compositions to include in training
        random_seed: Random seed for reproducibility
        train_ratio: Fraction of data for training
        id_test_ratio: Fraction of data for ID test

    Returns:
        Dict with train, id_test, ood_test data and metadata
    """
    np.random.seed(random_seed)

    # Define anchors
    movement_anchors = {
        ('move_left', 'move_left'),
        ('move_right', 'move_right'),
        ('move_up', 'move_up'),
        ('move_down', 'move_down'),
    }
    collection_anchors = {
        ('collect_tree',),
        ('collect_stone',),
        ('collect_coal',),
        ('collect_iron',),
        ('collect_diamond',),
    }
    anchors = movement_anchors | collection_anchors

    # Get all unique compositions
    all_compositions = set(obs['composition'] for obs in all_observations)

    # Separate anchor and non-anchor compositions
    anchor_compositions = all_compositions & anchors
    non_anchor_compositions = all_compositions - anchors

    # Split non-anchors into train and OOD
    non_anchor_list = list(non_anchor_compositions)
    np.random.shuffle(non_anchor_list)

    split_idx = int(len(non_anchor_list) * alpha)
    train_non_anchors = set(non_anchor_list[:split_idx])
    ood_non_anchors = set(non_anchor_list[split_idx:])

    # Build final composition sets
    train_compositions = anchor_compositions | train_non_anchors
    ood_compositions = ood_non_anchors

    # Shuffle all observations
    np.random.shuffle(all_observations)

    # Split into train/id_test/ood portions
    n = len(all_observations)
    train_end = int(n * train_ratio)
    id_test_end = train_end + int(n * id_test_ratio)

    train_pool = all_observations[:train_end]
    id_test_pool = all_observations[train_end:id_test_end]
    ood_pool = all_observations[id_test_end:]

    # Filter by composition
    train_data = [obs for obs in train_pool if obs['composition'] in train_compositions]
    id_test_raw = [obs for obs in id_test_pool if obs['composition'] in train_compositions]
    ood_test_raw = [obs for obs in ood_pool if obs['composition'] in ood_compositions]

    # Create paired data
    id_test_paired = create_paired_test_data(id_test_raw, random_seed=random_seed)
    ood_test_paired = create_paired_test_data(ood_test_raw, random_seed=random_seed)

    return {
        'train': train_data,
        'id_test': id_test_paired,
        'ood_test': ood_test_paired,
        'id_test_raw': id_test_raw,
        'ood_test_raw': ood_test_raw,
        'train_compositions': train_compositions,
        'ood_compositions': ood_compositions,
    }


def generate_data(args):
    """Main data generation function."""

    print("=" * 60)
    print("MiniCrafter Exhaustive Data Generation")
    print("=" * 60)
    print(f"Number of maps: {args.num_maps}")
    print(f"Start positions per map: {args.num_start_positions}")
    print(f"Alpha (training fraction): {args.alpha}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate exhaustive transitions from each map
    print("\n1. Generating exhaustive transitions...")
    all_observations = []

    for map_idx in tqdm(range(args.num_maps), desc="Maps"):
        seed = args.seed + map_idx
        transitions = generate_exhaustive_transitions(
            seed=seed,
            num_start_positions=args.num_start_positions
        )
        all_observations.extend(transitions)

        # Progress logging
        if (map_idx + 1) % 100 == 0:
            print(f"   Map {map_idx + 1}/{args.num_maps}: {len(all_observations)} total transitions")

    print(f"   Total transitions generated: {len(all_observations)}")

    # Aggregate by composition
    print("\n2. Aggregating by composition...")
    composition_dict = aggregate_by_composition(all_observations)
    print(f"   Unique compositions: {len(composition_dict)}")

    # Print composition statistics
    print("\n   Top 15 most common compositions:")
    sorted_comps = sorted(composition_dict.items(), key=lambda x: len(x[1]), reverse=True)
    for i, (comp, obs_list) in enumerate(sorted_comps[:15]):
        print(f"     {i+1}. {comp}: {len(obs_list)} observations")

    # Print length distribution
    length_counts = defaultdict(int)
    for obs in all_observations:
        length_counts[obs['length']] += 1
    print(f"\n   Length distribution:")
    for length, count in sorted(length_counts.items()):
        pct = count / len(all_observations) * 100
        print(f"     Length {length}: {count} ({pct:.1f}%)")

    # Split by composition
    print(f"\n3. Splitting data (alpha={args.alpha})...")
    splits = split_by_composition(
        all_observations,
        alpha=args.alpha,
        random_seed=args.seed
    )

    print(f"   Train compositions: {len(splits['train_compositions'])}")
    print(f"   OOD compositions: {len(splits['ood_compositions'])}")
    print(f"   Train data: {len(splits['train'])}")
    print(f"   ID test raw: {len(splits['id_test_raw'])}")
    print(f"   OOD test raw: {len(splits['ood_test_raw'])}")
    print(f"   ID test pairs: {len(splits['id_test'])}")
    print(f"   OOD test pairs: {len(splits['ood_test'])}")

    # Save datasets
    print("\n4. Saving datasets...")

    with open(output_dir / 'train.pkl', 'wb') as f:
        pickle.dump(splits['train'], f)
    print(f"   Saved: train.pkl ({len(splits['train'])} observations)")

    with open(output_dir / 'id_test_paired.pkl', 'wb') as f:
        pickle.dump(splits['id_test'], f)
    print(f"   Saved: id_test_paired.pkl ({len(splits['id_test'])} pairs)")

    with open(output_dir / 'ood_test_paired.pkl', 'wb') as f:
        pickle.dump(splits['ood_test'], f)
    print(f"   Saved: ood_test_paired.pkl ({len(splits['ood_test'])} pairs)")

    with open(output_dir / 'id_test_raw.pkl', 'wb') as f:
        pickle.dump(splits['id_test_raw'], f)
    print(f"   Saved: id_test_raw.pkl ({len(splits['id_test_raw'])} observations)")

    with open(output_dir / 'ood_test_raw.pkl', 'wb') as f:
        pickle.dump(splits['ood_test_raw'], f)
    print(f"   Saved: ood_test_raw.pkl ({len(splits['ood_test_raw'])} observations)")

    # Save statistics
    statistics = {
        'total_observations': len(all_observations),
        'unique_compositions': len(composition_dict),
        'composition_counts': {str(comp): len(obs) for comp, obs in composition_dict.items()},
        'length_distribution': dict(length_counts),
        'train_compositions': [str(c) for c in sorted(splits['train_compositions'])],
        'ood_compositions': [str(c) for c in sorted(splits['ood_compositions'])],
        'train_size': len(splits['train']),
        'id_test_raw_size': len(splits['id_test_raw']),
        'ood_test_raw_size': len(splits['ood_test_raw']),
        'id_test_pairs': len(splits['id_test']),
        'ood_test_pairs': len(splits['ood_test']),
        'args': vars(args),
    }

    with open(output_dir / 'statistics.json', 'w') as f:
        json.dump(statistics, f, indent=2)
    print(f"   Saved: statistics.json")

    print("\n" + "=" * 60)
    print("Data generation complete!")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate exhaustive compositional data for MiniCrafter')
    parser.add_argument('--num_maps', type=int, default=1000,
                        help='Number of different maps to generate')
    parser.add_argument('--num_start_positions', type=int, default=5,
                        help='Number of start positions per map')
    parser.add_argument('--alpha', type=float, default=0.33,
                        help='Fraction of non-anchor compositions in training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--output_dir', type=str, default='data/crafter_exhaustive',
                        help='Output directory')

    args = parser.parse_args()
    generate_data(args)
