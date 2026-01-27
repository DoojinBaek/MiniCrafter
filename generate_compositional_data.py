"""
Generate compositional training data for MiniCrafter Neural Programmer.

This script generates episodes with non-overlapping observation segments.
Each observation is a (before_state, after_state) pair with variable length (1-2 steps).

Usage:
    python generate_compositional_data.py \\
        --num_episodes 1000 \\
        --max_steps 200 \\
        --alpha 0.33 \\
        --output_dir data/crafter_compositional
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
    # Get semantic view
    semantic = env._sem_view()  # (9, 7) grid with material indices

    # Get player position and direction
    player_pos = env._player.pos  # (x, y)
    player_facing = env._player.facing  # (dx, dy)

    # Create unified state
    # semantic.shape is (width, height) = (9, 7)
    width, height = semantic.shape
    num_cells = width * height
    num_materials = 9  # water, grass, stone, path, sand, tree, coal, iron, diamond
    num_agent_channels = 5  # no_agent, up, down, left, right

    state = np.zeros((num_cells, num_materials + num_agent_channels), dtype=np.float32)

    # Fill cell types (one-hot)
    # cell_idx = x * height + y (column-major order to match env._mat_map[x, y])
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
    # Channel 9: no_agent (1 for all cells except player position)
    # Channels 10-13: up, down, left, right (1 only at player position)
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
                # Agent is at this cell - set direction channel
                dir_idx = dir_to_idx.get(tuple(player_facing), 10)  # default to up if unknown
                state[cell_idx, dir_idx] = 1.0
            else:
                # No agent at this cell - set no_agent channel
                state[cell_idx, 9] = 1.0

    return state


def collect_episode(env, policy_fn, max_steps):
    """
    Collect a full episode trajectory with all states and actions.
    Only records transitions where the state actually changed in a meaningful way.

    Args:
        env: MiniCrafter environment
        policy_fn: Function that takes (env, state) and returns action index
        max_steps: Maximum number of steps

    Returns:
        List of transition dicts with keys: state, action, next_state
    """
    trajectory = []
    state = get_unified_state(env)
    prev_achievements = env._player.achievements.copy()

    for t in range(max_steps):
        # Get action from policy
        action_idx = policy_fn(env, state)
        action_name = env.action_names[action_idx]

        # Step environment
        obs, reward, done, info = env.step(action_idx)
        next_state = get_unified_state(env)
        curr_achievements = env._player.achievements.copy()

        # Check if action was successful
        action_successful = True
        if action_name.startswith('collect_'):
            # For collect actions, check if achievement increased
            resource_type = action_name.split('_')[1]
            achievement_name = f'collect_{resource_type}'
            if curr_achievements[achievement_name] == prev_achievements[achievement_name]:
                # Collection failed - skip this transition
                action_successful = False

        # Only store successful transitions that changed the state
        if action_successful and not np.array_equal(state, next_state):
            trajectory.append({
                'state': state.copy(),
                'action': action_name,
                'action_idx': action_idx,
                'next_state': next_state.copy(),
                'reward': reward,
                'done': done,
            })

        state = next_state
        prev_achievements = curr_achievements

        if done:
            break

    return trajectory


def sample_observations(trajectory, length_distribution):
    """
    Sample non-overlapping observations from trajectory.

    Args:
        trajectory: List of (state, action, next_state) tuples
        length_distribution: Dict mapping length -> probability
                            e.g., {1: 0.5, 2: 0.5} for uniform L ∈ {1,2}

    Returns:
        List of observation dicts with keys: before, after, composition, length
    """
    observations = []
    pointer = 0

    # Normalize distribution
    total = sum(length_distribution.values())
    normalized_dist = {k: v/total for k, v in length_distribution.items()}
    lengths = list(normalized_dist.keys())
    probs = [normalized_dist[k] for k in lengths]

    while pointer < len(trajectory):
        # Sample observation length
        length = np.random.choice(lengths, p=probs)

        # Check if we have enough steps remaining
        if pointer + length > len(trajectory):
            length = len(trajectory) - pointer

        if length == 0:
            break

        # Extract observation
        before_state = trajectory[pointer]['state']
        after_state = trajectory[pointer + length - 1]['next_state']

        # Extract composition (sequence of GT actions)
        composition = tuple(
            trajectory[pointer + i]['action']
            for i in range(length)
        )

        # Filter out observations with no change (before == after)
        if not np.array_equal(before_state, after_state):
            observations.append({
                'before': before_state,
                'after': after_state,
                'composition': composition,
                'length': length
            })

        # Move pointer (non-overlapping!)
        pointer += length

    return observations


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
    Each pair consists of exactly 2 observations with the same composition.

    Args:
        observations: List of observation dicts
        random_seed: Random seed for reproducibility

    Returns:
        List of pairs: [(obs1, obs2), (obs3, obs4), ...]
        Each pair has the same composition and can be used for transferability eval.
    """
    np.random.seed(random_seed)

    # Group by composition
    composition_groups = defaultdict(list)
    for obs in observations:
        composition_groups[obs['composition']].append(obs)

    # Create pairs of 2 observations from each composition
    paired_data = []
    for comp, obs_list in composition_groups.items():
        # Shuffle observations
        np.random.shuffle(obs_list)

        # Create pairs (each pair has exactly 2 observations)
        num_pairs = len(obs_list) // 2
        for i in range(num_pairs):
            pair = (obs_list[2*i], obs_list[2*i + 1])
            paired_data.append({
                'composition': comp,
                'obs1': pair[0],
                'obs2': pair[1]
            })

    return paired_data


def split_episodes_by_composition(all_episodes, alpha=0.33, random_seed=42):
    """
    Split episodes into train/ID-test/OOD-test based on composition coverage.

    Episodes are split at the episode level to avoid data leakage.
    Test data is organized as paired data for transferability evaluation.

    Args:
        all_episodes: List of episode dicts with 'episode_idx' and 'observations'
        alpha: Fraction of non-anchor compositions to include in training
        random_seed: Random seed for reproducibility

    Returns:
        Dict with keys:
            - train: List of observations (unpaired, for training)
            - id_test: Dict of composition -> list of observations (paired)
            - ood_test: Dict of composition -> list of observations (paired)
            - train_compositions, ood_compositions: Sets of compositions
            - train_episodes, id_test_episodes, ood_test_episodes: Counts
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
    all_compositions = set()
    for episode in all_episodes:
        for obs in episode['observations']:
            all_compositions.add(obs['composition'])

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

    # Split episodes sequentially: 70% train, 10% ID test, 20% OOD test
    num_episodes = len(all_episodes)
    train_end = int(num_episodes * 0.7)
    id_test_end = train_end + int(num_episodes * 0.1)

    train_episodes = all_episodes[:train_end]
    id_test_episodes = all_episodes[train_end:id_test_end]
    ood_episodes = all_episodes[id_test_end:]

    # Filter observations by composition
    # Train: keep only train compositions (unpaired list)
    train_data = []
    for episode in train_episodes:
        for obs in episode['observations']:
            if obs['composition'] in train_compositions:
                train_data.append(obs)

    # ID test: keep only train compositions, then group for pairing
    id_test_raw = []
    for episode in id_test_episodes:
        for obs in episode['observations']:
            if obs['composition'] in train_compositions:
                id_test_raw.append(obs)

    # Create paired data for ID test (pairs of 2 observations each)
    id_test_paired = create_paired_test_data(id_test_raw, random_seed=random_seed)

    # OOD test: keep only OOD compositions, then group for pairing
    ood_test_raw = []
    for episode in ood_episodes:
        for obs in episode['observations']:
            if obs['composition'] in ood_compositions:
                ood_test_raw.append(obs)

    # Create paired data for OOD test (pairs of 2 observations each)
    ood_test_paired = create_paired_test_data(ood_test_raw, random_seed=random_seed)

    return {
        'train': train_data,
        'id_test': id_test_paired,  # Dict: composition -> [obs1, obs2, ...]
        'ood_test': ood_test_paired,  # Dict: composition -> [obs1, obs2, ...]
        'id_test_raw': id_test_raw,  # Also keep raw list for self-explainability
        'ood_test_raw': ood_test_raw,  # Also keep raw list for self-explainability
        'train_compositions': train_compositions,
        'ood_compositions': ood_compositions,
        'train_episodes': len(train_episodes),
        'id_test_episodes': len(id_test_episodes),
        'ood_test_episodes': len(ood_episodes)
    }


def curate_alpha_split(composition_dict, alpha=0.33, random_seed=42):
    """
    DEPRECATED: Use split_episodes_by_composition instead.

    Split compositions into train/ID-test/OOD-test.

    Args:
        composition_dict: Dict mapping composition -> list of observations
        alpha: Fraction of non-anchor compositions to include in training
        random_seed: Random seed for reproducibility

    Returns:
        Dict with keys: train, id_test, ood_test, train_compositions, ood_compositions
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

    # Separate anchor and non-anchor compositions
    anchor_compositions = {c: obs for c, obs in composition_dict.items() if c in anchors}
    non_anchor_compositions = {c: obs for c, obs in composition_dict.items() if c not in anchors}

    # Split non-anchors
    non_anchor_list = list(non_anchor_compositions.keys())
    np.random.shuffle(non_anchor_list)

    split_idx = int(len(non_anchor_list) * alpha)
    train_non_anchors = non_anchor_list[:split_idx]
    ood_non_anchors = non_anchor_list[split_idx:]

    # Build final splits
    train_compositions = set(anchors) | set(train_non_anchors)
    ood_compositions = set(ood_non_anchors)

    # Collect observations
    train_data = []
    id_test_data = []  # Same compositions as train, different instances
    ood_test_data = []

    for comp, obs_list in composition_dict.items():
        if comp in train_compositions:
            # Split instances: 80% train, 20% ID-test
            np.random.shuffle(obs_list)
            split = int(len(obs_list) * 0.8)
            train_data.extend(obs_list[:split])
            id_test_data.extend(obs_list[split:])
        elif comp in ood_compositions:
            ood_test_data.extend(obs_list)

    return {
        'train': train_data,
        'id_test': id_test_data,
        'ood_test': ood_test_data,
        'train_compositions': train_compositions,
        'ood_compositions': ood_compositions
    }


def random_policy(env, state):
    """Simple random policy."""
    return np.random.randint(0, env.action_space.n)


def generate_data(args):
    """Main data generation function."""

    print("=" * 60)
    print("MiniCrafter Compositional Data Generation")
    print("=" * 60)
    print(f"Number of episodes: {args.num_episodes}")
    print(f"Max steps per episode: {args.max_steps}")
    print(f"Alpha (training fraction): {args.alpha}")
    print(f"Length distribution: {args.length_dist}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse length distribution
    length_dist = {}
    for item in args.length_dist.split(','):
        length, prob = item.split(':')
        length_dist[int(length)] = float(prob)

    # Collect episodes (keep track of which episode each observation came from)
    print("\n1. Collecting episodes...")
    all_episodes = []  # List of (episode_idx, observations_list)

    for ep_idx in range(args.num_episodes):
        # Create environment with different seed for each episode
        seed = args.seed + ep_idx
        env = mini_crafter.Env(mode='mdp', peaceful=True, seed=seed)
        env.reset()

        # Collect trajectory
        trajectory = collect_episode(env, random_policy, args.max_steps)

        # Sample observations
        observations = sample_observations(trajectory, length_dist)

        # Store episode with its observations
        if len(observations) > 0:
            all_episodes.append({
                'episode_idx': ep_idx,
                'observations': observations
            })

        # Progress logging every 10 episodes
        if (ep_idx + 1) % 10 == 0:
            total_obs = sum(len(ep['observations']) for ep in all_episodes)
            print(f"   Episode {ep_idx + 1}/{args.num_episodes}: {total_obs} observations so far")

    total_observations = sum(len(ep['observations']) for ep in all_episodes)
    print(f"   Total episodes with observations: {len(all_episodes)}")
    print(f"   Total observations collected: {total_observations}")

    # Aggregate by composition (for statistics)
    print("\n2. Aggregating by composition...")
    all_observations = []
    for episode in all_episodes:
        all_observations.extend(episode['observations'])
    composition_dict = aggregate_by_composition(all_observations)
    print(f"   Unique compositions: {len(composition_dict)}")

    # Print composition statistics
    print("\n   Top 10 most common compositions:")
    sorted_comps = sorted(composition_dict.items(), key=lambda x: len(x[1]), reverse=True)
    for i, (comp, obs_list) in enumerate(sorted_comps[:10]):
        print(f"     {i+1}. {comp}: {len(obs_list)} observations")

    # Split episodes by composition coverage
    print(f"\n3. Splitting episodes (alpha={args.alpha})...")
    splits = split_episodes_by_composition(all_episodes, alpha=args.alpha, random_seed=args.seed)

    print(f"   Train compositions: {len(splits['train_compositions'])}")
    print(f"   OOD compositions: {len(splits['ood_compositions'])}")
    print(f"   Train episodes: {splits['train_episodes']}")
    print(f"   ID test episodes: {splits['id_test_episodes']}")
    print(f"   OOD test episodes: {splits['ood_test_episodes']}")
    print(f"   Train data: {len(splits['train'])}")
    print(f"   ID test data: {len(splits['id_test'])}")
    print(f"   OOD test data: {len(splits['ood_test'])}")

    # Compute statistics for paired test data
    id_test_num_pairs = len(splits['id_test'])
    ood_test_num_pairs = len(splits['ood_test'])

    # Count unique compositions in paired data
    id_test_compositions = set(p['composition'] for p in splits['id_test'])
    ood_test_compositions_in_pairs = set(p['composition'] for p in splits['ood_test'])

    print(f"\n   Paired test data statistics:")
    print(f"     ID test: {id_test_num_pairs} pairs from {len(id_test_compositions)} compositions")
    print(f"     OOD test: {ood_test_num_pairs} pairs from {len(ood_test_compositions_in_pairs)} compositions")

    # Save datasets
    print("\n4. Saving datasets...")

    with open(output_dir / 'train.pkl', 'wb') as f:
        pickle.dump(splits['train'], f)
    print(f"   Saved: {output_dir / 'train.pkl'} ({len(splits['train'])} observations)")

    # Save paired test data (for transferability evaluation)
    with open(output_dir / 'id_test_paired.pkl', 'wb') as f:
        pickle.dump(splits['id_test'], f)
    print(f"   Saved: {output_dir / 'id_test_paired.pkl'} ({id_test_num_pairs} pairs from {len(id_test_compositions)} compositions)")

    with open(output_dir / 'ood_test_paired.pkl', 'wb') as f:
        pickle.dump(splits['ood_test'], f)
    print(f"   Saved: {output_dir / 'ood_test_paired.pkl'} ({ood_test_num_pairs} pairs from {len(ood_test_compositions_in_pairs)} compositions)")

    # Also save raw test data (for self-explainability evaluation)
    with open(output_dir / 'id_test_raw.pkl', 'wb') as f:
        pickle.dump(splits['id_test_raw'], f)
    print(f"   Saved: {output_dir / 'id_test_raw.pkl'} ({len(splits['id_test_raw'])} observations)")

    with open(output_dir / 'ood_test_raw.pkl', 'wb') as f:
        pickle.dump(splits['ood_test_raw'], f)
    print(f"   Saved: {output_dir / 'ood_test_raw.pkl'} ({len(splits['ood_test_raw'])} observations)")

    # Count pairs per composition
    id_pairs_per_comp = defaultdict(int)
    for p in splits['id_test']:
        id_pairs_per_comp[str(p['composition'])] += 1

    ood_pairs_per_comp = defaultdict(int)
    for p in splits['ood_test']:
        ood_pairs_per_comp[str(p['composition'])] += 1

    # Save statistics
    statistics = {
        'total_observations': len(all_observations),
        'unique_compositions': len(composition_dict),
        'composition_counts': {str(comp): len(obs) for comp, obs in composition_dict.items()},
        'train_compositions': [str(c) for c in sorted(splits['train_compositions'])],
        'ood_compositions': [str(c) for c in sorted(splits['ood_compositions'])],
        'train_size': len(splits['train']),
        'id_test_raw_size': len(splits['id_test_raw']),
        'ood_test_raw_size': len(splits['ood_test_raw']),
        'id_test_paired': {
            'num_pairs': id_test_num_pairs,
            'num_compositions': len(id_test_compositions),
            'pairs_per_composition': dict(id_pairs_per_comp)
        },
        'ood_test_paired': {
            'num_pairs': ood_test_num_pairs,
            'num_compositions': len(ood_test_compositions_in_pairs),
            'pairs_per_composition': dict(ood_pairs_per_comp)
        },
        'args': vars(args),
    }

    with open(output_dir / 'statistics.json', 'w') as f:
        json.dump(statistics, f, indent=2)
    print(f"   Saved: {output_dir / 'statistics.json'}")

    print("\n" + "=" * 60)
    print("Data generation complete!")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate compositional data for MiniCrafter')
    parser.add_argument('--num_episodes', type=int, default=1000,
                        help='Number of episodes to generate')
    parser.add_argument('--max_steps', type=int, default=200,
                        help='Maximum steps per episode')
    parser.add_argument('--alpha', type=float, default=0.33,
                        help='Fraction of non-anchor compositions in training')
    parser.add_argument('--length_dist', type=str, default='1:0.5,2:0.5',
                        help='Length distribution (e.g., "1:0.5,2:0.5")')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--output_dir', type=str, default='data/crafter_compositional',
                        help='Output directory')

    args = parser.parse_args()
    generate_data(args)
