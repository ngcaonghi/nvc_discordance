import jax.numpy as jnp
import jax
from typing import Dict
from .mcbr_parameters import StenNVCParams, MicrovasculatureParams, AscendingVeinParams, PialVeinParams, LBRGlobalParams

# ==============================================================================
# HELPERS
# ==============================================================================
SMALL_FLOAT = 1e-6
def _calculate_flow_grubb(val_alpha, val_tau, vol, flow_in, params_v0, params_f0):
    safe_alpha = jnp.where(val_alpha > SMALL_FLOAT, val_alpha, 1.0)
    num = (params_v0 * vol ** (1. / safe_alpha) + params_f0 * val_tau * flow_in)
    den = (params_v0 + params_f0 * val_tau)
    return num / den

# ==============================================================================
# INTEGRATING FUNCTIONS
# ==============================================================================
def step_sten_nvc(yk, inputs, params: StenNVCParams):
    """
    Time integration step for the Sten et al. Pyramidal NVC model.

    Args:
        yk (jnp.ndarray): Current state [4]: [AA, PGE2, PGE2_vsm, V_a]
        inputs (dict):
            - 'ca': Calcium signal (scalar or 1D array if generalized)
            - 'stiffness_scale': (Optional) multiplier for K_a (e.g., DOI effect). Default 1.0.
        params (StenNVCParams): Static parameters.

    Returns:
        tuple: (next_yk, outputs)
            outputs includes flow driver 'f_a' to be used for mcBR.
    """
    AA = yk[0]
    PGE2 = yk[1]
    PGE2_vsm = yk[2]
    V_a = yk[3]
    u_Ca = jnp.maximum(0.0, inputs['ca']) # Ca2+ input
    scale = inputs.get('stiffness_scale', 1.0) # accommodating DOI effects
    current_Ka = params.K_a * scale

    # --- Pyramidal -> PGE2 ---
    rate_cox = params.k_COX * AA / (params.Km_COX + AA + 1e-9) # Michaelis-Menten kinetics for COX
    dAA = params.k_PLA * u_Ca - rate_cox
    dPGE2 = rate_cox - params.k_PGE2 * PGE2
    dPGE2_vsm = params.k_PGE2 * PGE2 - params.sink_PGE2 * PGE2_vsm # signal arriving at smooth muscle

    # --- Vasoactive drive ---
    G = params.ky_PGE2 * PGE2_vsm # PGE2_vsm is 0

    # --- Arteriolar volume dynamics ---
    elastic_term = (current_Ka - (V_a / params.V_a0)) / (current_Ka - 1.0) # elastic recoil force (Barrett 2012)
    damping = 0.5 * (V_a - params.V_a0)
    dVa = (1.0 / params.k_vis_a) * (elastic_term + G - damping - 1.0)

    # --- Integration ---
    next_AA = AA + params.dt * dAA
    next_PGE2 = PGE2 + params.dt * dPGE2
    next_PGE2_vsm = PGE2_vsm + params.dt * dPGE2_vsm
    next_Va = V_a + params.dt * dVa
    next_AA = jnp.maximum(next_AA, 0.0)
    next_PGE2 = jnp.maximum(next_PGE2, 0.0)
    next_PGE2_vsm = jnp.maximum(next_PGE2_vsm, 0.0)
    next_Va = jnp.maximum(next_Va, 0.1) # Volume clamp
    next_yk = jnp.stack([next_AA, next_PGE2, next_PGE2_vsm, next_Va])

    # --- Flow driver ---
    f_out = (next_Va / params.V_a0) ** 2

    outputs = {
        'f_a': f_out,
        'G': G,
        'V_a': next_Va,
        'state': next_yk
    }

    return next_yk, outputs


def step_microvasculature(yk, inputs, params: MicrovasculatureParams):
    """
    Time integration step for the microvascular component.

    Args:
        yk (jnp.ndarray): Current state [K, 2].
        inputs (dict): Dictionary containing 'f_a' and optional 'm'.
        params (MicrovasculatureParams): Static parameters.

    Returns:
        tuple: (next_yk [K, 2], {'f': jnp.ndarray [K], 'state': jnp.exp(next_yk) [K, 2], 'cmro2': jnp.ndarray [K]})
    """
    f_a = inputs['f_a']
    m = inputs.get('m', None)
    Xk = jnp.exp(yk)

    # Inflation vs deflation
    tau_v = jnp.where((f_a - Xk[:, 0]) < 0, params.tau_v_de, params.tau_v_in)

    # Blood outflow
    f_v_grubb = _calculate_flow_grubb(params.alpha_v, tau_v, Xk[:, 0], f_a, params.V0v, params.F0v)
    f_v_linear = f_a
    f_v = jnp.where(params.alpha_v > SMALL_FLOAT, f_v_grubb, f_v_linear)

    # Change in blood volume
    dv_v = (f_a - f_v) / params.t0v

    # Change in dHb
    if m is None:
        n_vec = jnp.ones(params.K) * params.n
        m_calc = (f_a + n_vec - 1) / n_vec
    else:
        m_calc = m

    dHb_v = (m_calc - f_v * Xk[:, 1] / Xk[:, 0]) / params.t0v

    # Euler
    next_yk_0 = yk[:, 0] + params.dt * (dv_v / Xk[:, 0])
    next_yk_1 = yk[:, 1] + params.dt * (dHb_v / Xk[:, 1])

    next_yk = jnp.stack([next_yk_0, next_yk_1], axis=1)

    outputs = {
        'f': f_v,
        'state': jnp.exp(next_yk),
        'cmro2': m_calc
    }

    return next_yk, outputs


def step_ascending_vein(yk, tau_d_state, inputs, params: AscendingVeinParams):
    """
    Time integration step for the ascending vein component.

    Args:
        yk (jnp.ndarray): Ascending vein state [K, 2]
        tau_d_state (float): Scalar tau from previous step
        inputs (dict): Dict with 'f_d' (from AV) and 'state' (from AV)
        params (AscendingVeinParams): Static parameters.

    Returns:
        tuple: (next_yk, next_tau_d, {'f': f_d, 'state': jnp.exp(next_yk)})
    """
    f_v = inputs['f']
    mv_state = inputs['state']
    Xk_d = jnp.exp(yk)

    f_d_list = []
    dv_d_list = []
    dHb_d_list = []
    f_d_below_norm = 0.0

    for i in range(params.K - 1, -1, -1):
        # Inflow
        flow_local_dim = f_v[i] * params.F0v[i]

        # Flow from below = normalized flow * CBF0 of below layer
        if i == params.K - 1:
            flow_below_dim = 0.0
        else:
            flow_below_dim = f_d_below_norm * params.F0d[i + 1]
        inflow_dim = flow_local_dim + flow_below_dim
        inflow_norm = inflow_dim / params.F0d[i] # Normalize after adding local flow

        # Outflow a la Grubb
        tau = tau_d_state[i]
        num = params.V0d[i] * Xk_d[i, 0] ** (1. / params.alpha_d[i]) + params.F0d[i] * tau * inflow_norm
        den = params.V0d[i] + params.F0d[i] * tau
        f_d_grubb = num / den

        # Select linear or Grubb
        f_d_val = jnp.where(params.alpha_d[i] > 1e-6, f_d_grubb, inflow_norm)

        # Integrate
        dv_val = (inflow_norm - f_d_val) / params.t0d[i]
        flux_local = (f_v[i] * params.F0v[i] / params.F0d[i]) * (mv_state[i, 1] / mv_state[i, 0])
        if i == params.K - 1:
            flux_below = 0.0
        else:
            flux_below = (f_d_below_norm * params.F0d[i + 1] / params.F0d[i]) * (Xk_d[i + 1, 1] / Xk_d[i + 1, 0])
        flux_total = flux_local + flux_below
        dHb_val = (flux_total - f_d_val * Xk_d[i, 1] / Xk_d[i, 0]) / params.t0d[i]
        f_d_list.append(f_d_val)
        dv_d_list.append(dv_val)
        dHb_d_list.append(dHb_val)

        # Update
        f_d_below_norm = f_d_val

    # Reverse arrays
    f_d = jnp.stack(f_d_list[::-1])
    dv_d = jnp.stack(dv_d_list[::-1])
    dHb_d = jnp.stack(dHb_d_list[::-1])

    next_yk_0 = yk[:, 0] + params.dt * (dv_d / Xk_d[:, 0])
    next_yk_1 = yk[:, 1] + params.dt * (dHb_d / Xk_d[:, 1])
    next_yk = jnp.stack([next_yk_0, next_yk_1], axis=1)

    next_tau_d = jnp.where(dv_d < 0, params.tau_d_de, params.tau_d_in)

    return next_yk, next_tau_d, {'f': f_d, 'state': jnp.exp(next_yk)}


def step_pial_vein(yp, tau_p_state, inputs, params: PialVeinParams):
    """
    Time integration step for the pial vein component.

    Args:
        yp (jnp.ndarray): Pial state [2]
        tau_p_state (float): Scalar tau from previous step
        inputs (dict): Dict with 'f' (from AV) and 'state' (from AV)
        params (PialVeinParams): Static parameters.

    Returns:
        tuple: (next_yk, next_tau_p, outputs_dict)
    """
    f_d_sup = inputs['f'][0]
    av_state_sup = inputs['state'][0]  # [2]

    Xp = jnp.exp(yp)  # [1, 2] or [2]

    # Outflow
    vol_p = Xp[0]
    dhb_p = Xp[1]

    # Grubb's branch
    safe_alpha = jnp.where(params.alpha_p > SMALL_FLOAT, params.alpha_p, 1.0)
    num_grubb = (params.V0p * vol_p ** (1. / safe_alpha) + params.F0p * tau_p_state * f_d_sup)
    den_grubb = (params.V0p + params.F0p * tau_p_state)
    f_p_grubb = num_grubb / den_grubb

    # Switch
    f_p = jnp.where(params.alpha_p > 1e-6, f_p_grubb, f_d_sup)

    # dVolume
    dv_p = (f_d_sup - f_p) / params.t0p

    # dHb
    inflow_dhb = (f_d_sup * av_state_sup[1] / av_state_sup[0])
    dHb_p = (inflow_dhb - f_p * dhb_p / vol_p) / params.t0p

    # Integration
    next_yp_0 = yp[0] + params.dt * (dv_p / vol_p)
    next_yp_1 = yp[1] + params.dt * (dHb_p / dhb_p)
    next_yp = jnp.stack([next_yp_0, next_yp_1])

    # Update tau
    next_tau_p = jnp.where(dv_p < 0, params.tau_p_de, params.tau_p_in)

    outputs = {'f': f_p, 'state': jnp.exp(next_yp)}

    return next_yp, next_tau_p, outputs


def integrate_sten_nvc(
        ca_driver: jnp.ndarray,
        params: StenNVCParams,
        doi_scale: float = 1.0,
        initial_state: jnp.ndarray = None
) -> Dict[str, jnp.ndarray]:
    """
    Simulates the Sten NVC model to generate a blood flow driver.

    Args:
        ca_driver (jnp.ndarray): Calcium time series [T]
        params (StenNVCParams): Parameters
        doi_scale (float): Stiffness multiplier (1.0 = Control, >1.0 = DOI)
        initial_state (jnp.ndarray): Optional initial state [4]

    Returns:
        Dict containing time-series for:
        - 'f_a' : Flow driver
        - 'G': Vasoactive drive
        - 'V_a': Arteriolar volume
        - 'state': Full state history
    """
    T_steps = ca_driver.shape[0]
    if initial_state is None:
        initial_state = jnp.array([0.0, 0.0, 0.0, params.V_a0]) # [AA, PGE2, PGE2_vsm, V_a]

    def scan_body(carry, i):
        yk = carry
        u_ca = ca_driver[i]
        inputs = {'ca': u_ca, 'stiffness_scale': doi_scale}
        next_yk, out = step_sten_nvc(yk, inputs, params)
        return next_yk, out

    final_state, time_series = jax.lax.scan(scan_body, initial_state, jnp.arange(T_steps))
    return time_series


def integrate_wfoi_hemodynamics(
        flow_driver: jnp.ndarray,
        cmro2_driver: jnp.ndarray | None,
        params_mv: MicrovasculatureParams,
        params_av: AscendingVeinParams,
        initial_state_mv: jnp.ndarray = None,
        initial_state_av: jnp.ndarray = None
) -> Dict[str, jnp.ndarray]:
    """
    Simulates a 2-compartment (MV + AV), 1-layer (K=1) hemodynamic model
    optimized for matching WFOI data.

    Args:
        flow_driver (jnp.ndarray): Time series of normalized inflow f_a(t).
                                   Shape: (Time, 1) or (Time,).
        cmro2_driver (jnp.ndarray | None): Time series of normalized CMRO2 m(t).
                                           If None, coupled to flow via 'n'.
        params_mv (MicrovasculatureParams): Parameters for MV (must have K=1).
        params_av (AscendingVeinParams): Parameters for AV (must have K=1).
        initial_state_mv (jnp.ndarray, optional): Starting log(v, q) for MV.
        initial_state_av (jnp.ndarray, optional): Starting log(v, q) for AV.

    Returns:
        Dict containing time-series for:
        - 'hbt': Total Hemoglobin (Volume proxy)
        - 'hbr': Deoxy Hemoglobin
        - 'hbo': Oxy Hemoglobin
        - 'mv_state': Full state history of MV
        - 'av_state': Full state history of AV
    """
    # Input sanitization
    if flow_driver.ndim == 1:
        flow_driver = flow_driver[:, None]
    T_steps = flow_driver.shape[0]
    if cmro2_driver is not None:
        if cmro2_driver.ndim == 1:
            cmro2_driver = cmro2_driver[:, None]

    # State init
    if initial_state_mv is None:
        initial_state_mv = jnp.zeros((params_mv.K, 2))  # [1, 2]
    if initial_state_av is None:
        initial_state_av = jnp.zeros((params_av.K, 2))  # [1, 2]
    tau_av_init = jnp.full((params_av.K,), params_av.tau_d_in) # viscoelastic time constants

    # Define the scan loop
    def scan_body(carry, i):
        yk_mv, yk_av, tau_av = carry
        f_in = flow_driver[i]  # [1]
        m_in = cmro2_driver[i] if cmro2_driver is not None else None

        # --- MV ---
        mv_inputs = {'f_a': f_in, 'm': m_in}
        next_yk_mv, out_mv = step_microvasculature(yk_mv, mv_inputs, params_mv)

        # --- AV ---
        av_inputs = {
            'f': out_mv['f'],  # Flow from MV
            'state': out_mv['state']  # State of MV (needed for dHb flux)
        }
        next_yk_av, next_tau_av, out_av = step_ascending_vein(yk_av, tau_av, av_inputs, params_av)

        # --- Hb ---
        v_mv_norm = out_mv['state'][:, 0]  # v
        q_mv_norm = out_mv['state'][:, 1]  # q
        v_av_norm = out_av['state'][:, 0]
        q_av_norm = out_av['state'][:, 1]
        E0_mv = params_mv.E0v
        E0_av = params_av.E0d
        # HbT ~ V_total = V_mv + V_av
        hbt_val = params_mv.V0v * v_mv_norm + params_av.V0d * v_av_norm
        # HbR ~ Q_total = Q_mv + Q_av
        # Q_raw = Q0 * q_norm = (V0 * E0) * q_norm
        hbr_val = (params_mv.V0v * E0_mv * q_mv_norm) + (params_av.V0d * E0_av * q_av_norm)
        hbo_val = hbt_val - hbr_val
        new_carry = (next_yk_mv, next_yk_av, next_tau_av)

        output_slice = {
            'hbt': hbt_val,
            'hbr': hbr_val,
            'hbo': hbo_val,
            'mv_state': next_yk_mv,
            'av_state': next_yk_av
        }
        return new_carry, output_slice

    # Run scan
    init_carry = (initial_state_mv, initial_state_av, tau_av_init)
    final_carry, time_series = jax.lax.scan(scan_body, init_carry, jnp.arange(T_steps))

    return time_series


def integrate_mcbr_model(
        cbf_driver: jnp.ndarray,
        cmro2_driver: jnp.ndarray | None,
        params_mv: MicrovasculatureParams,
        params_av: AscendingVeinParams,
        params_pv: PialVeinParams,
        params_global: LBRGlobalParams,
        initial_states: Dict[str, jnp.ndarray] = None
) -> Dict[str, jnp.ndarray]:
    """
    JAX-compatible implementation of the full 3-compartment mcBR model.
    Simulates MV -> AV -> PV and computes laminar and pial BOLD responses.

    Args:
        cbf_driver: Input blood flow time series. Shape (Time, K).
        cmro2_driver: Input CMRO2 time series (optional). Shape (Time, K).
        params_mv, params_av, params_pv: Compartment parameters.
        params_global: Global parameters (contains H0, H0p).
        initial_states: Optional dictionary with 'mv', 'av', 'pv' initial states.
                        'mv'/'av': (K, 2), 'pv': (1, 2) or (2,).

    Returns:
        Dict containing:
        - 'lbr': Laminar BOLD signal (Time, K)
        - 'lbr_pial': Pial BOLD signal (Time, 1)
        - 'mv', 'av', 'pv': State histories
        - 'fv', 'fd', 'fp': Flow histories
    """
    T_steps, K = cbf_driver.shape
    if cmro2_driver is not None:
        assert cmro2_driver.shape == cbf_driver.shape
    if initial_states is None:
        initial_states = {}
    yk_mv_init = initial_states.get('mv', jnp.zeros((K, 2)))
    yk_av_init = initial_states.get('av', jnp.zeros((K, 2)))
    yk_pv_init = initial_states.get('pv', jnp.zeros((2,)))
    tau_av_init = jnp.full((K,), params_av.tau_d_in)
    tau_pv_init = params_pv.tau_p_in  # Scalar

    # Scan loop
    def scan_body(carry, i):
        yk_mv, yk_av, tau_av, yk_pv, tau_pv = carry
        f_in = cbf_driver[i]  # (K,)
        m_in = cmro2_driver[i] if cmro2_driver is not None else None

        # --- MV ---
        mv_inputs = {'f_a': f_in, 'm': m_in}
        next_yk_mv, out_mv = step_microvasculature(yk_mv, mv_inputs, params_mv)

        # --- AV ---
        av_inputs = {
            'f': out_mv['f'],
            'state': out_mv['state']
        }
        next_yk_av, next_tau_av, out_av = step_ascending_vein(yk_av, tau_av, av_inputs, params_av)

        # --- PV ---
        pv_inputs = {
            'f': jnp.array([out_av['f'][0]]),  # Pass as 1-element array
            'state': out_av['state']  # Full AV state (it will pick index 0)
        }
        next_yk_pv, next_tau_pv, out_pv = step_pial_vein(yk_pv, tau_pv, pv_inputs, params_pv)

        # --- BOLD ---
        v_v, q_v = out_mv['state'][:, 0], out_mv['state'][:, 1]
        v_d, q_d = out_av['state'][:, 0], out_av['state'][:, 1]
        v_p, q_p = out_pv['state'][0], out_pv['state'][1]
        # term1: volume-weighted non-linear q
        term1 = (1 - params_mv.V0vq - params_av.V0dq) * \
                (params_mv.k1v * params_mv.V0vq * (1 - q_v) + \
                 params_av.k1d * params_av.V0dq * (1 - q_d))
        # term2: dilution
        term2 = params_mv.k2v * params_mv.V0vq * (1 - q_v / v_v) + \
                params_av.k2d * params_av.V0dq * (1 - q_d / v_d)
        # term3: volume
        term3 = params_mv.k3v * params_mv.V0vq * (1 - v_v) + \
                params_av.k3d * params_av.V0dq * (1 - v_d)
        lbr_val = params_global.H0 * 100 * (term1 + term2 + term3)

        # --- Pial BOLD ---
        p_term1 = (1 - params_pv.V0pq) * (params_pv.k1p * params_pv.V0pq * (1 - q_p))
        p_term2 = params_pv.k2p * params_pv.V0pq * (1 - q_p / v_p)
        p_term3 = params_pv.k3p * params_pv.V0pq * (1 - v_p)
        lbr_pial_val = params_pv.H0p * 100 * (p_term1 + p_term2 + p_term3)

        new_carry = (next_yk_mv, next_yk_av, next_tau_av, next_yk_pv, next_tau_pv)
        output_slice = {
            'lbr': lbr_val,
            'lbr_pial': lbr_pial_val,
            'mv': out_mv['state'],
            'av': out_av['state'],
            'pv': out_pv['state'],
            'fv': out_mv['f'],
            'fd': out_av['f'],
            'fp': out_pv['f'],
            'cmro2': out_mv['cmro2']
        }
        return new_carry, output_slice

    # Run scan
    init_carry = (yk_mv_init, yk_av_init, tau_av_init, yk_pv_init, tau_pv_init)
    final_carry, time_series = jax.lax.scan(scan_body, init_carry, jnp.arange(T_steps))

    return time_series