class Forced:
    """Stand-in for an autotuned kernel that always uses one given config."""
    def __init__(self, tuner, cfg): self.k, self.cfg = getattr(tuner, "fn", tuner), cfg
    def __getitem__(self, grid):
        c = self.cfg; g = grid({**c.kwargs, "num_warps": c.num_warps}) if callable(grid) else grid
        return lambda *a, **kw: self.k[g](*a, **kw, **c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages)
