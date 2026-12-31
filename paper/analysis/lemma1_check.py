"""Numerical check of Lemma 1 (Appendix A.1).

python paper/analysis/lemma1_check.py   (CPU, a few seconds)
For random logits (u_g, u_l) in [-8, 8] (wider ranges lose float64 precision in 1 - p, not in the formula) and labels y, compares the autograd derivative of the noisy-OR binary cross-entropy with the
closed forms of Lemma 1, and checks the bound |dL/du_l| <= eps / (4 (1 - eps)) when p_g >= 1 - eps.
"""
import torch

torch.manual_seed(0)
u = torch.empty(200000, 2, dtype=torch.float64).uniform_(-8, 8).requires_grad_(True)
y = torch.randint(0, 2, (len(u),), dtype=torch.float64)
pg, pl = torch.sigmoid(u[:, 0]), torch.sigmoid(u[:, 1])
p = 1 - (1 - pg) * (1 - pl)
L = -(y * torch.log(p) + (1 - y) * torch.log1p(-p))
(g,) = torch.autograd.grad(L.sum(), u)
pg, pl, p = pg.detach(), pl.detach(), p.detach()
closed = torch.where(y == 0, pl, -(1 - pg) * pl * (1 - pl) / p)
err = (g[:, 1] - closed).abs().max().item()
assert err < 1e-9, err
for eps in (0.5, 0.1, 0.01, 1e-3):
    m = (y == 1) & (pg >= 1 - eps)
    worst = g[m, 1].abs().max().item()
    assert worst <= eps / (4 * (1 - eps)) + 1e-12, (eps, worst)
    print(f"eps {eps:<6} outliers with p_g >= 1 - eps: {int(m.sum()):6d}   max |dL/du_l| {worst:.2e}   bound {eps / (4 * (1 - eps)):.2e}")
print(f"closed form vs autograd: max abs error {err:.1e}. Lemma 1 holds on 200,000 random cases.")
