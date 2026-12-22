"""Host-side arithmetic shared by the bindings and the fake (shape-only) ops."""


def max_tiles_bound(total_rows: int, num_experts: int, bm: int) -> int:
    """Upper bound on the tiles a routing of `total_rows` rows over `num_experts` can need:
    sum_g ceil(c_g / bm) < total_rows / bm + min(num_experts, total_rows)."""
    nonempty = min(total_rows, num_experts)
    return (total_rows + bm - 1) // bm + nonempty
