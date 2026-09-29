from typing import Dict
import torch

from .TensorAlgebra import compute_trace


def _compute_z_terms_matrix(
        Z_over_chi: torch.Tensor,
        h: torch.Tensor,
        d1_chi: torch.Tensor,
) -> torch.Tensor:
    """Vectorised z_terms for all (i,j)."""
    z_h = torch.einsum("...k,...ik->...i", Z_over_chi, h)
    z_dchi = torch.einsum("...k,...k->...", Z_over_chi, d1_chi)
    return (
            z_h.unsqueeze(-1) * d1_chi.unsqueeze(-2)
            + d1_chi.unsqueeze(-1) * z_h.unsqueeze(-2)
            - h * z_dchi.unsqueeze(-1).unsqueeze(-1)
    )


def _compute_z_terms(i, j, Z_over_chi, h, d1_chi):
    """Backward-compatible scalar (i,j) view."""
    return _compute_z_terms_matrix(Z_over_chi, h, d1_chi)[..., i, j]


def _compute_ricci_Z_reference(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        d2: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        chris: Dict[str, torch.Tensor],
        Z_over_chi: torch.Tensor,
        GR_SPACEDIM: int = 3,
):
    """Original loop implementation retained for regression tests."""
    dtype = vars["chi"].dtype
    out_LL = torch.zeros_like(vars["h"], dtype=dtype)

    covd = torch.zeros_like(vars["h"], dtype=dtype)
    for k in range(3):
        for l in range(3):
            covd[..., k, l] = d2["chi"][..., k, l]
            for m in range(3):
                covd[..., k, l] -= chris["ULL"][..., m, k, l] * d1["chi"][..., m]

    chris_LLU = torch.zeros_like(chris["ULL"], dtype=dtype)
    box = torch.zeros_like(vars["chi"], dtype=dtype)
    dchi2 = torch.zeros_like(vars["chi"], dtype=dtype)
    for i in range(3):
        for j in range(3):
            box += covd[..., i, j] * h_UU[..., i, j]
            dchi2 += d1["chi"][..., i] * d1["chi"][..., j] * h_UU[..., i, j]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    chris_LLU[..., i, j, k] += h_UU[..., k, l] * chris["LLL"][..., i, j, l]

    for i in range(3):
        for j in range(3):
            hat = torch.zeros_like(vars["chi"], dtype=dtype)
            for k in range(3):
                hat += 0.5 * (
                        vars["h"][..., k, i] * d1["Gamma"][..., k, j]
                        + vars["h"][..., k, j] * d1["Gamma"][..., k, i]
                )
                hat += 0.5 * vars["Gamma"][..., k] * d1["h"][..., i, j, k]
                for l in range(3):
                    hat += (
                            -0.5 * h_UU[..., k, l] * d2["h"][..., i, j, k, l]
                            + chris["ULL"][..., k, l, i] * chris_LLU[..., j, k, l]
                            + chris["ULL"][..., k, l, j] * chris_LLU[..., i, k, l]
                            + chris["ULL"][..., k, i, l] * chris_LLU[..., k, j, l]
                    )
            ricci_chi = 0.5 * (
                    (GR_SPACEDIM - 2) * covd[..., i, j]
                    + vars["h"][..., i, j] * box
                    - (
                            (GR_SPACEDIM - 2) * d1["chi"][..., i] * d1["chi"][..., j]
                            + GR_SPACEDIM * vars["h"][..., i, j] * dchi2
                    ) / (2 * vars["chi"])
            )
            z = _compute_z_terms(i, j, Z_over_chi, vars["h"], d1["chi"])
            out_LL[..., i, j] = (ricci_chi + vars["chi"] * hat + z) / vars["chi"]
    return {"LL": out_LL, "scalar": vars["chi"] * compute_trace(out_LL, h_UU)}


def compute_ricci_Z(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        d2: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        chris: Dict[str, torch.Tensor],
        Z_over_chi: torch.Tensor,
        GR_SPACEDIM: int = 3,
):
    """Vectorised Ricci_Z, algebraically identical to the reference loops."""
    h = vars["h"]
    chi = vars["chi"]
    dchi = d1["chi"]

    covd = d2["chi"] - torch.einsum("...mkl,...m->...kl", chris["ULL"], dchi)
    box = torch.einsum("...ij,...ij->...", covd, h_UU)
    dchi2 = torch.einsum("...i,...j,...ij->...", dchi, dchi, h_UU)
    chris_LLU = torch.einsum("...kl,...ijl->...ijk", h_UU, chris["LLL"])

    hat = 0.5 * (
            torch.einsum("...ki,...kj->...ij", h, d1["Gamma"])
            + torch.einsum("...kj,...ki->...ij", h, d1["Gamma"])
    )
    hat = hat + 0.5 * torch.einsum("...k,...ijk->...ij", vars["Gamma"], d1["h"])
    hat = hat - 0.5 * torch.einsum("...kl,...ijkl->...ij", h_UU, d2["h"])
    hat = hat + torch.einsum("...kli,...jkl->...ij", chris["ULL"], chris_LLU)
    hat = hat + torch.einsum("...klj,...ikl->...ij", chris["ULL"], chris_LLU)
    hat = hat + torch.einsum("...kil,...kjl->...ij", chris["ULL"], chris_LLU)

    outer_dchi = dchi.unsqueeze(-1) * dchi.unsqueeze(-2)
    ricci_chi = 0.5 * (
            (GR_SPACEDIM - 2) * covd
            + h * box.unsqueeze(-1).unsqueeze(-1)
            - (
                    (GR_SPACEDIM - 2) * outer_dchi
                    + GR_SPACEDIM * h * dchi2.unsqueeze(-1).unsqueeze(-1)
            ) / (2 * chi.unsqueeze(-1).unsqueeze(-1))
    )

    z = _compute_z_terms_matrix(Z_over_chi, h, dchi)
    LL = (ricci_chi + chi.unsqueeze(-1).unsqueeze(-1) * hat + z) / chi.unsqueeze(-1).unsqueeze(-1)
    return {"LL": LL, "scalar": chi * compute_trace(LL, h_UU)}


def _compute_d1_chris_contracted_reference(h_UU, d1_h, d2_h):
    dtype = h_UU.dtype
    out = torch.zeros_like(h_UU, dtype=dtype)
    for i in range(3):
        for j in range(3):
            for m in range(3):
                for n in range(3):
                    for p in range(3):
                        d1_terms = torch.zeros_like(h_UU[..., 0, 0], dtype=dtype)
                        for q in range(3):
                            for r in range(3):
                                d1_terms += -h_UU[..., q, r] * (
                                        d1_h[..., n, q, j] * d1_h[..., m, p, r]
                                        + d1_h[..., m, n, j] * d1_h[..., p, q, r]
                                )
                        out[..., i, j] += h_UU[..., i, m] * h_UU[..., n, p] * (
                                d2_h[..., m, n, j, p] + d1_terms
                        )
    return out


def _compute_d1_chris_contracted(h_UU, d1_h, d2_h):
    """Vectorised/factored form of the expensive five-index contraction."""
    # second-derivative part: sum_np h^np d2 h_mn,jp, then raise m with h^im
    d2_mj = torch.einsum("...np,...mnjp->...mj", h_UU, d2_h)

    # First product in d1_terms:
    # -h^qr d_j h_nq d_r h_mp
    q_contracted = torch.einsum("...qr,...nqj->...njr", h_UU, d1_h)
    d1a_mj = torch.einsum("...np,...njr,...mpr->...mj", h_UU, q_contracted, d1_h)

    # Second product:
    # -h^qr d_j h_mn d_r h_pq
    p_trace = torch.einsum("...qr,...pqr->...p", h_UU, d1_h)
    d1b_mj = torch.einsum("...np,...p,...mnj->...mj", h_UU, p_trace, d1_h)

    return torch.einsum("...im,...mj->...ij", h_UU, d2_mj - d1a_mj - d1b_mj)


def compute_ricci_Z_general(
        vars: Dict[str, torch.Tensor],
        d1: Dict[str, torch.Tensor],
        d2: Dict[str, torch.Tensor],
        h_UU: torch.Tensor,
        chris: Dict[str, torch.Tensor],
        dZ_coeff: float,
        GR_SPACEDIM: int = 3,
):
    Z0 = torch.zeros_like(d1["chi"])
    ricci = compute_ricci_Z(vars, d1, d2, h_UU, chris, Z0, GR_SPACEDIM)

    contracted = torch.einsum("...jk,...ijk->...i", h_UU, chris["ULL"])
    d1_contracted = _compute_d1_chris_contracted(h_UU, d1["h"], d2["h"])
    delta = d1_contracted - d1["Gamma"]

    correction = 0.5 * (
            torch.einsum("...mi,...mj->...ij", vars["h"], delta)
            + torch.einsum("...mj,...mi->...ij", vars["h"], delta)
            + torch.einsum("...m,...ijm->...ij", contracted - vars["Gamma"], d1["h"])
    )
    ricci["LL"] = ricci["LL"] + (1.0 - 0.5 * float(dZ_coeff)) * correction

    Z_over_chi = 0.5 * (vars["Gamma"] - contracted)
    if float(dZ_coeff) != 0.0:
        z = _compute_z_terms_matrix(Z_over_chi, vars["h"], d1["chi"])
        ricci["LL"] = ricci["LL"] + 0.5 * float(dZ_coeff) * z / vars["chi"].unsqueeze(-1).unsqueeze(-1)

    ricci["scalar"] = vars["chi"] * compute_trace(ricci["LL"], h_UU)
    return ricci


def compute_ricci(vars, d1, d2, h_UU, chris, GR_SPACEDIM: int = 3):
    return compute_ricci_Z_general(
        vars, d1, d2, h_UU, chris, dZ_coeff=0.0, GR_SPACEDIM=GR_SPACEDIM
    )
