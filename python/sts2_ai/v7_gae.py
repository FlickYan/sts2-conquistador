"""Brain v7 Decoupled Macro/Combat GAE & Combat-Terminal Bootstrap Engine.

Implements Apotheosis-inspired hierarchical credit assignment cleanly without engine rewrites:
  1. Macro Sub-Trajectory GAE (30-55 steps/run):
     - Extracts macro decision indices (map_select, card_reward, shop, rest_site, event_choice,
       out-of-combat card_select, reward_screen).
     - Aggregates clean macro/outcome rewards across intervening combat rooms.
     - Computes high-gamma GAE (gamma_macro=0.995, lam_macro=0.97) strictly against V_macro(y),
       giving Floor 1-15 deckbuilding & pathing decisions 10x higher credit-assignment SNR!
  2. Combat Segment GAE (8-35 steps/fight):
     - Isolates every contiguous combat sequence [c_start .. c_end] into its own bounded episode.
     - On surviving combat and exiting to macro state `c_end + 1`, bootstraps W_combat(x) directly
       from `V_macro(y_{c_end + 1})` (or `post_combat_v_macro` in Stage-1 Combat Arena)!
     - On death inside combat, bootstraps strictly to 0.0 (plus terminal defeat reward).
     - On final-boss victory inside combat, bootstraps to 0.0 (receives full victory reward).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class DecoupledGaeResult:
    advantages: list[float]          # Per-step advantage (routed to combat or macro)
    returns: list[float]             # Per-step target return (for W_combat on combat steps, V_macro on macro steps)
    macro_indices: list[int]         # Indices belonging to macro sub-trajectory
    combat_segments: list[tuple[int, int]]  # Inclusive (start, end) combat intervals


def compute_decoupled_gae(
    in_combat: Sequence[bool],
    macro_rewards: Sequence[float],
    combat_rewards: Sequence[float],
    dones: Sequence[bool],
    v_macro: Sequence[float],
    w_combat: Sequence[float],
    gamma_macro: float = 0.995,
    lam_macro: float = 0.97,
    gamma_combat: float = 0.99,
    lam_combat: float = 0.95,
    combat_terminal_weight: float = 1.0,
) -> DecoupledGaeResult:
    """Compute decoupled GAE over a single episode (or concatenated episodes delimited by `dones`).

    Args:
        in_combat: True if step t is a combat step (combat_play or combat card_select).
        macro_rewards: Clean macro/run-level rewards (floor progress, boss/victory/defeat terminal).
            Combat-only micro shaping should NOT be placed here.
        combat_rewards: Per-step combat rewards (lightweight shaping + death/victory terminal on final step).
        dones: True on the terminal step of an episode.
        v_macro: Predicted V_macro(s_t) values (meaningful on macro steps).
        w_combat: Predicted W_combat(s_t) values (meaningful on combat steps).
        gamma_macro: Discount factor across macro transitions (~30-55 steps/run).
        lam_macro: GAE lambda for macro credit assignment.
        gamma_combat: Discount factor inside a single combat (~8-35 steps/fight).
        lam_combat: GAE lambda inside a single combat.
        combat_terminal_weight: Scale on post-combat V_macro bootstrap (default 1.0).
    """
    n = len(in_combat)
    assert len(macro_rewards) == n and len(combat_rewards) == n and len(dones) == n
    assert len(v_macro) == n and len(w_combat) == n

    advantages = [0.0] * n
    returns = [0.0] * n
    all_macro_indices: list[int] = []
    all_combat_segments: list[tuple[int, int]] = []

    if n == 0:
        return DecoupledGaeResult(advantages, returns, all_macro_indices, all_combat_segments)

    # Split into individual episodes via `dones`
    ep_start = 0
    while ep_start < n:
        ep_end = ep_start
        while ep_end < n - 1 and not dones[ep_end]:
            ep_end += 1
        # Episode covers [ep_start .. ep_end] inclusive
        _compute_single_episode_decoupled_gae(
            ep_start=ep_start,
            ep_end=ep_end,
            in_combat=in_combat,
            macro_rewards=macro_rewards,
            combat_rewards=combat_rewards,
            dones=dones,
            v_macro=v_macro,
            w_combat=w_combat,
            gamma_macro=gamma_macro,
            lam_macro=lam_macro,
            gamma_combat=gamma_combat,
            lam_combat=lam_combat,
            combat_terminal_weight=combat_terminal_weight,
            advantages=advantages,
            returns=returns,
            macro_indices_out=all_macro_indices,
            combat_segments_out=all_combat_segments,
        )
        ep_start = ep_end + 1

    return DecoupledGaeResult(
        advantages=advantages,
        returns=returns,
        macro_indices=all_macro_indices,
        combat_segments=all_combat_segments,
    )


def _compute_single_episode_decoupled_gae(
    ep_start: int,
    ep_end: int,
    in_combat: Sequence[bool],
    macro_rewards: Sequence[float],
    combat_rewards: Sequence[float],
    dones: Sequence[bool],
    v_macro: Sequence[float],
    w_combat: Sequence[float],
    gamma_macro: float,
    lam_macro: float,
    gamma_combat: float,
    lam_combat: float,
    combat_terminal_weight: float,
    advantages: list[float],
    returns: list[float],
    macro_indices_out: list[int],
    combat_segments_out: list[tuple[int, int]],
) -> None:
    # 1. Macro Sub-Trajectory GAE
    macro_idx = [t for t in range(ep_start, ep_end + 1) if not in_combat[t]]
    macro_indices_out.extend(macro_idx)

    m_len = len(macro_idx)
    if m_len > 0:
        # Aggregate all macro_rewards from macro_idx[k] up to (but not including) macro_idx[k+1],
        # or up through ep_end for the final macro step (capturing terminal victory/defeat in final combat!).
        agg_r = [0.0] * m_len
        for k in range(m_len):
            s = macro_idx[k]
            e = macro_idx[k + 1] if k + 1 < m_len else ep_end + 1
            agg_r[k] = sum(float(macro_rewards[t]) for t in range(s, e))

        gae = 0.0
        for k in range(m_len - 1, -1, -1):
            t_cur = macro_idx[k]
            is_last_macro = (k == m_len - 1)
            if is_last_macro:
                # If the episode terminated (dones[ep_end]), next_val is 0.0; if truncated, bootstrap v_macro[t_cur]
                next_val = 0.0 if dones[ep_end] else float(v_macro[t_cur])
                not_done = 0.0 if dones[ep_end] else 1.0
            else:
                next_val = float(v_macro[macro_idx[k + 1]])
                not_done = 1.0

            delta = agg_r[k] + gamma_macro * next_val * not_done - float(v_macro[t_cur])
            gae = delta + gamma_macro * lam_macro * not_done * gae
            advantages[t_cur] = gae
            returns[t_cur] = gae + float(v_macro[t_cur])

    # 2. Combat Segment GAE (each contiguous combat block is its own short episode!)
    t = ep_start
    while t <= ep_end:
        if not in_combat[t]:
            t += 1
            continue
        c_start = t
        while t + 1 <= ep_end and in_combat[t + 1]:
            t += 1
        c_end = t
        combat_segments_out.append((c_start, c_end))

        # Determine combat terminal bootstrap value at c_end:
        #   - If episode ended on c_end (death or final-boss victory): bootstrap = 0.0 (terminal reward in combat_rewards[c_end])
        #   - If combat ended cleanly and transitioned to post-combat macro state (c_end + 1 <= ep_end):
        #     bootstrap = combat_terminal_weight * V_macro(y_{c_end + 1})!
        if c_end == ep_end:
            terminal_bootstrap = 0.0 if dones[ep_end] else float(w_combat[c_end])
            term_not_done = 0.0 if dones[ep_end] else 1.0
        else:
            # Guaranteed not in_combat[c_end + 1] by contiguous segmentation
            terminal_bootstrap = combat_terminal_weight * float(v_macro[c_end + 1])
            term_not_done = 1.0

        gae = 0.0
        for s in range(c_end, c_start - 1, -1):
            if s == c_end:
                next_val = terminal_bootstrap
                # Note: at combat exit, we DO bootstrap V_macro(y_{c_end+1}), while terminating GAE carry across rooms
                delta = float(combat_rewards[s]) + gamma_combat * next_val * term_not_done - float(w_combat[s])
                gae = delta
            else:
                next_val = float(w_combat[s + 1])
                delta = float(combat_rewards[s]) + gamma_combat * next_val - float(w_combat[s])
                gae = delta + gamma_combat * lam_combat * gae
            advantages[s] = gae
            returns[s] = gae + float(w_combat[s])

        t += 1


def compute_combat_arena_gae(
    combat_rewards: Sequence[float],
    w_combat: Sequence[float],
    won_combat: bool,
    post_combat_v_macro: float,
    gamma_combat: float = 0.99,
    lam_combat: float = 0.95,
    combat_terminal_weight: float = 1.0,
) -> tuple[list[float], list[float]]:
    """Stage-1 Combat Arena single-fight GAE anchored directly to frozen/teacher V_macro(post_combat)."""
    n = len(combat_rewards)
    assert len(w_combat) == n
    if n == 0:
        return [], []

    advantages = [0.0] * n
    returns = [0.0] * n
    terminal_bootstrap = (combat_terminal_weight * float(post_combat_v_macro)) if won_combat else 0.0

    gae = 0.0
    for s in range(n - 1, -1, -1):
        if s == n - 1:
            delta = float(combat_rewards[s]) + gamma_combat * terminal_bootstrap - float(w_combat[s])
            gae = delta
        else:
            delta = float(combat_rewards[s]) + gamma_combat * float(w_combat[s + 1]) - float(w_combat[s])
            gae = delta + gamma_combat * lam_combat * gae
        advantages[s] = gae
        returns[s] = gae + float(w_combat[s])

    return advantages, returns
