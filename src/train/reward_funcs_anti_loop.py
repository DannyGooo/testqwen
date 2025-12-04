"""
Anti-repetition reward for GRPO training.

Uses GROUND-TRUTH BASELINE approach with TWO independent factors:

1. Compression Severity (ALWAYS applied)
   - Measures how much more compressible generated text is vs ground-truth
   - Formula: severity = (gt_ratio - gen_ratio) / gt_ratio
   - High severity = very repetitive content

2. Position Multiplier (ONLY if loop is detected)
   - Loops tend to start at some point and continue to the end
   - If loop start is detected: apply position penalty
   - If no loop detected: use severity only (multiplier = 1.0)

Position detection uses LZ77 FACTORIZATION (Lempel-Ziv):
   - Same algorithm used by gzip, zlib, and professional compressors
   - At each position, finds longest substring that appeared before
   - When match length suddenly becomes large → repetition starts
   - Mature, battle-tested algorithm for duplicate detection

Final reward:
  - If loop detected: (1 - severity) × position_multiplier
  - If no loop detected: (1 - severity)
"""

import zlib
from typing import List, Tuple, Optional


# =============================================================================
# MAIN REWARD FUNCTION
# =============================================================================

def anti_repetition_reward(completions, assistant=None, **kwargs) -> List[float]:
    """
    Reward function using GROUND-TRUTH compression ratio as baseline.
    
    Two independent factors:
    - Severity: ALWAYS computed from compression ratio
    - Position: ONLY applied if loop pattern is actually detected (via LZ77)
    
    Args:
        completions: List of generated HTML strings
        assistant: List of ground-truth HTML strings (one per prompt)
        **kwargs: Additional arguments (ignored)
    
    Returns:
        List of reward scores (0-1), where 1 = no repetition, 0 = severe early repetition
    """
    rewards = []
    
    # Pre-compute ground-truth compression ratios
    gt_ratios = []
    if assistant:
        for gt in assistant:
            gt_ratios.append(_get_compression_ratio(gt))
    
    num_gt = len(gt_ratios) if gt_ratios else 0
    
    for i, completion in enumerate(completions):
        # Get ground-truth ratio for this completion
        if num_gt > 0:
            gt_ratio = gt_ratios[i % num_gt]
        else:
            gt_ratio = 0.40  # Fallback
        
        # Calculate generated text compression ratio
        gen_ratio = _get_compression_ratio(completion)
        
        # Calculate severity relative to ground-truth (ALWAYS)
        severity = _relative_severity(gen_ratio, gt_ratio)
        
        # Base score from severity
        base_score = 1.0 - severity
        
        # Try to detect actual loop start position using LZ77
        loop_position = _detect_loop_start_lz77(completion, severity)
        
        if loop_position >= 0:
            # Loop detected: apply position penalty
            position_multiplier = _continuous_position_multiplier(
                loop_position, len(completion)
            )
            reward = base_score * position_multiplier
        else:
            # No loop detected: use severity only
            reward = base_score
        
        rewards.append(reward)
    
    return rewards


# =============================================================================
# COMPRESSION UTILITIES
# =============================================================================

def _get_compression_ratio(text: str) -> float:
    """Calculate compression ratio for text using zlib."""
    if not text or len(text) < 50:
        return 0.50
    
    try:
        text_bytes = text.encode('utf-8')
        compressed_len = len(zlib.compress(text_bytes, level=6))
        return compressed_len / len(text_bytes)
    except Exception:
        return 0.50


def _relative_severity(gen_ratio: float, gt_ratio: float) -> float:
    """Calculate severity relative to ground-truth compression ratio."""
    if gt_ratio <= 0.01:
        return 1.0 - (gen_ratio / 0.50) if gen_ratio < 0.50 else 0.0
    
    if gen_ratio >= gt_ratio:
        return 0.0
    
    severity = (gt_ratio - gen_ratio) / gt_ratio
    return max(0.0, min(1.0, severity))


# =============================================================================
# LZ77 / LEMPEL-ZIV FACTORIZATION
# =============================================================================

def _detect_loop_start_lz77(text: str, severity: float) -> int:
    """
    Detect loop start position using LZ77/Lempel-Ziv factorization.
    
    This is the SAME algorithm used by gzip, zlib, and professional compressors.
    It's the most mature and battle-tested approach for detecting repetition.
    
    Algorithm:
    1. At each position i, find the longest match in text[0:i]
    2. When match length becomes consistently large → repetition started
    3. Return the first position where this pattern begins
    
    Args:
        text: Text to analyze
        severity: Pre-computed severity (used for thresholding)
    
    Returns:
        Character position where loop starts, or -1 if no loop detected
    """
    text_len = len(text)
    
    # Too short for meaningful detection
    if text_len < 100:
        return -1
    
    # No significant repetition
    if severity < 0.10:
        return -1
    
    # Compute LZ77 match lengths at sampled positions
    # (Full computation would be O(n²), so we sample for efficiency)
    match_lengths = _compute_lz77_match_lengths(text, severity)
    
    if not match_lengths:
        return -1
    
    # Find where match lengths become consistently large
    return _analyze_match_lengths(match_lengths, text_len, severity)


def _compute_lz77_match_lengths(text: str, severity: float) -> List[Tuple[int, int]]:
    """
    Compute LZ77-style longest previous match lengths at sampled positions.
    
    For efficiency, we sample positions rather than computing for every character.
    The sampling density adapts based on text length.
    
    Returns:
        List of (position, match_length) tuples
    """
    text_len = len(text)
    
    # Adaptive sampling: denser for shorter texts
    if text_len < 500:
        step = 10
    elif text_len < 2000:
        step = 20
    elif text_len < 5000:
        step = 40
    else:
        step = 60
    
    # Maximum lookback window (like zlib's 32KB window, but adaptive)
    max_window = min(text_len - 1, max(500, text_len // 2))
    
    # Minimum match length to consider significant
    min_match = 8
    
    match_lengths = []
    
    # Start after enough context has been established
    start_pos = max(50, text_len // 20)
    
    for pos in range(start_pos, text_len - min_match, step):
        # Find longest match in the lookback window
        match_len = _find_longest_match(text, pos, max_window, min_match)
        match_lengths.append((pos, match_len))
    
    return match_lengths


def _find_longest_match(text: str, pos: int, max_window: int, min_match: int) -> int:
    """
    Find the longest substring starting at 'pos' that appears earlier in text.
    
    This is the core of LZ77 factorization:
    - Look for text[pos:pos+L] somewhere in text[max(0, pos-max_window):pos]
    - Return the longest L found
    
    Optimized with early termination and hash-based quick checks.
    """
    text_len = len(text)
    max_match_len = min(text_len - pos, 200)  # Cap match length for efficiency
    
    if max_match_len < min_match:
        return 0
    
    # Lookback window
    window_start = max(0, pos - max_window)
    
    # Quick hash check: look for matching prefix of length min_match
    target = text[pos:pos + min_match]
    
    best_match = 0
    
    # Search backwards from position (recent matches more likely for loops)
    search_start = pos - min_match
    search_end = window_start - 1
    
    # Use Python's find for efficiency (C implementation)
    search_pos = search_start
    while search_pos > search_end:
        # Find previous occurrence of target
        found = text.rfind(target, window_start, search_pos + 1)
        if found == -1:
            break
        
        # Extend the match as far as possible
        match_len = min_match
        while (match_len < max_match_len and 
               pos + match_len < text_len and
               text[found + match_len] == text[pos + match_len]):
            match_len += 1
        
        if match_len > best_match:
            best_match = match_len
            
            # Early termination if we found a very long match
            if best_match >= 50:
                break
        
        search_pos = found - 1
    
    return best_match


def _analyze_match_lengths(match_lengths: List[Tuple[int, int]], 
                           text_len: int, severity: float) -> int:
    """
    Analyze LZ77 match lengths to find where loop starts.
    
    Key insight: When a loop starts:
    - Match lengths suddenly become large (the loop is copying previous content)
    - Match lengths stay large (the loop continues)
    
    We detect the FIRST position where:
    1. Match length exceeds threshold, AND
    2. Subsequent positions also have high match lengths (consistency check)
    """
    if len(match_lengths) < 5:
        return -1
    
    # Adaptive threshold based on severity
    # Higher severity = lower threshold (we expect more obvious loops)
    base_threshold = max(15, int(30 * (1 - severity * 0.5)))
    
    # Moving average for smoothing
    window_size = min(5, len(match_lengths) // 3)
    
    # Calculate smoothed match lengths
    smoothed = []
    for i in range(len(match_lengths)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(match_lengths), i + window_size // 2 + 1)
        avg = sum(ml for _, ml in match_lengths[start_idx:end_idx]) / (end_idx - start_idx)
        smoothed.append((match_lengths[i][0], avg))
    
    # Find first position where smoothed match length exceeds threshold
    # with consistency check (next few positions also high)
    for i in range(len(smoothed) - 2):
        pos, avg_len = smoothed[i]
        
        if avg_len >= base_threshold:
            # Consistency check: next 2 positions should also be high
            next_lens = [ml for _, ml in smoothed[i+1:i+3]]
            if all(ml >= base_threshold * 0.7 for ml in next_lens):
                return pos
    
    # Fallback: find the first significant jump in match length
    for i in range(1, len(smoothed)):
        prev_pos, prev_len = smoothed[i-1]
        curr_pos, curr_len = smoothed[i]
        
        # Detect sudden jump
        if curr_len > prev_len + 20 and curr_len >= base_threshold:
            return curr_pos
    
    # If high severity but no clear transition, estimate
    if severity > 0.6:
        # High severity suggests early loop
        estimated_ratio = 0.1 + (1 - severity) * 0.8
        return int(text_len * estimated_ratio)
    
    return -1


# =============================================================================
# POSITION MULTIPLIER
# =============================================================================

def _continuous_position_multiplier(position: int, total_length: int) -> float:
    """
    Convert repetition start position to a CONTINUOUS LINEAR penalty multiplier.
    
    - Position 0%   → Multiplier 0.2 (80% penalty - worst case)
    - Position 50%  → Multiplier 0.6 (40% penalty)
    - Position 100% → Multiplier 1.0 (0% penalty - best case)
    
    Linear formula: multiplier = 0.2 + 0.8 × (position / total_length)
    """
    if position < 0 or total_length == 0:
        return 1.0  # No position penalty
    
    relative_pos = min(1.0, max(0.0, position / total_length))
    multiplier = 0.2 + (0.8 * relative_pos)
    
    return multiplier
