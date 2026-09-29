import math
import torch
from typing import Dict

from .TensorAlgebra import compute_trace, raise_all
from .CCZ4Geometry import compute_ricci


def complex_scalar_field_matter_terms_mini_boson(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        *,
        scalar_mass: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Matter source terms for a mini-boson star (vectorised)."""
    phi_re = vars["phi_Re"]
    phi_im = vars["phi_Im"]
    pi_re = vars["Pi_Re"]
    pi_im = vars["Pi_Im"]

    mod_phi_sq = phi_re.square() + phi_im.square()
    mod_pi_sq = pi_re.square() + pi_im.square()

    grad_re = d1["phi_Re"]
    grad_im = d1["phi_Im"]
    grad_phi_sq = vars["chi"] * (
            torch.einsum("...ij,...i,...j->...", h_UU, grad_re, grad_re)
            + torch.einsum("...ij,...i,...j->...", h_UU, grad_im, grad_im)
    )

    Si = pi_re.unsqueeze(-1) * grad_re + pi_im.unsqueeze(-1) * grad_im
    potential = (float(scalar_mass) ** 2) * mod_phi_sq
    rho = 0.5 * (mod_pi_sq + grad_phi_sq) + 0.5 * potential
    return {"rho": rho, "Si": Si}


def constraint_equations(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        d2: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        chris: Dict[str, torch.Tensor],
        GR_SPACEDIM: int = 3,
        cosmological_constant: float = 0,
        matter_terms: Dict[str, torch.Tensor] | None = None,
        G_Newton: float = 1.0,
        compute_abs_terms: bool = True,
) -> Dict[str, torch.Tensor]:
    """Hamiltonian and momentum constraints.

    ``compute_abs_terms=False`` skips diagnostic decompositions that are not
    used by NumRelSR training, reducing allocations and elementwise work.
    """
    dtype = vars["chi"].dtype

    ricci = compute_ricci(vars, d1, d2, h_UU, chris, GR_SPACEDIM)
    A_UU = raise_all(vars["A"], h_UU)
    tr_A2 = compute_trace(vars["A"], A_UU)

    Ham = ricci["scalar"] + (GR_SPACEDIM - 1) * vars["K"].square() / GR_SPACEDIM - tr_A2
    Ham = Ham - 2 * cosmological_constant

    # covd_A[..., i,j,k] = nabla_i A_jk
    covd_A = d1["A"].permute(0, 1, 2, 3, 5, 6, 4).clone()
    covd_A -= torch.einsum("...lij,...lk->...ijk", chris["ULL"], vars["A"])
    covd_A -= torch.einsum("...lik,...lj->...ijk", chris["ULL"], vars["A"])

    Mom = -(GR_SPACEDIM - 1.0) * d1["K"] / GR_SPACEDIM
    covd_A_term = torch.einsum("...jk,...kji->...i", h_UU, covd_A)

    chi_regularised = torch.clamp_min(vars["chi"], vars["chi"].new_tensor(1e-6))
    d1_chi_term = -GR_SPACEDIM * torch.einsum(
        "...jk,...ij,...k->...i", h_UU, vars["A"], d1["chi"]
    ) / (2 * chi_regularised.unsqueeze(-1))
    Mom = Mom + covd_A_term + d1_chi_term

    if matter_terms is not None:
        rho = matter_terms.get("rho", None)
        Si = matter_terms.get("Si", None)
        if rho is not None:
            Ham = Ham - 16.0 * math.pi * float(G_Newton) * rho
        if Si is not None:
            Mom = Mom - 8.0 * math.pi * float(G_Newton) * Si

    out = {"Ham": Ham, "Mom": Mom}

    if compute_abs_terms:
        Ham_abs_terms = (
                torch.abs(ricci["scalar"])
                + torch.abs(tr_A2)
                + torch.abs((GR_SPACEDIM - 1) * vars["K"].square() / GR_SPACEDIM)
                + 2.0 * abs(cosmological_constant)
        )
        Mom_abs_terms = (
                torch.abs(-(GR_SPACEDIM - 1.0) * d1["K"] / GR_SPACEDIM)
                + torch.abs(covd_A_term)
                + torch.abs(d1_chi_term)
        )
        if matter_terms is not None:
            rho = matter_terms.get("rho", None)
            Si = matter_terms.get("Si", None)
            if rho is not None:
                Ham_abs_terms = Ham_abs_terms + 16.0 * math.pi * float(G_Newton) * torch.abs(rho)
            if Si is not None:
                Mom_abs_terms = Mom_abs_terms + 8.0 * math.pi * float(G_Newton) * torch.abs(Si)
        out["Ham_abs_terms"] = Ham_abs_terms
        out["Mom_abs_terms"] = Mom_abs_terms

    return out


def constraint_equations_compiled(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        d2: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        chris: Dict[str, torch.Tensor],
        GR_SPACEDIM: int = 3,
        cosmological_constant: float = 0,
        matter_terms: Dict[str, torch.Tensor] | None = None,
        G_Newton: float = 1.0,
        compute_abs_terms: bool = True,
) -> Dict[str, torch.Tensor]:
    return constraint_equations(
        vars, d1, d2, h_UU, chris,
        GR_SPACEDIM=GR_SPACEDIM,
        cosmological_constant=cosmological_constant,
        matter_terms=matter_terms,
        G_Newton=G_Newton,
        compute_abs_terms=compute_abs_terms,
    )
