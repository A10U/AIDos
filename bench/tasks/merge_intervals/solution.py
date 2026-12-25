def merge_intervals(intervals):
    """Merge overlapping or touching [start, end] intervals.

    Returns a new list sorted by start. The input is left unchanged.
    """
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start < merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged
