import warnings
from types import SimpleNamespace
from typing import List, Set, Union, NamedTuple
import numpy as np
import jax.numpy as jnp

# ==============================================================================
# BASE PARAMETERS (K-independent)
# ==============================================================================

BASE_PARAMS = {
    # Simulation parameters
    'T': 40.0,  # Default time-course duration (s)

    # Baseline physiological parameters
    'V0t': 2.5,  # Total CBV0 in gray matter (mL)
    'V0t_p': 2.5,  # Total CBV0 in pial vein (mL)
    'w_v': 0.5,  # CBV0 fraction of microvasculature
    's_v': 0.0,  # Slope of CBV increase in venules
    's_d': 0.3,  # Slope of CBV increase in ascending vein
    't0v_scalar': 1.0,  # Transit time through microvasculature (s)
    'E0v_scalar': 0.4,  # Baseline OEF in venules
    'E0d_scalar': 0.4,  # Baseline OEF in ascending veins
    'E0p': 0.4,  # Baseline OEF in pial vein

    # User-defined depth-specific fractions (optional, default to None)
    'x_v_user': None,
    'x_d_user': None,

    # CBF-CBV-CMRO2 coupling parameters
    'alpha_v_scalar': 0.35,  # Grubb's exponent for venules
    'alpha_d_scalar': 0.2,  # Grubb's exponent for ascending vein
    'alpha_p': 0.2,  # Grubb's exponent for pial vein
    'n_scalar': 4.0,  # n-ratio for CBF-CMRO2 coupling
    'tau_v_in_scalar': 2.0,  # Dynamic uncoupling (venules, inflation)
    'tau_v_de_scalar': 2.0,  # Dynamic uncoupling (venules, deflation)
    'tau_d_in_scalar': 2.0,  # Dynamic uncoupling (ascending vein, inflation)
    'tau_d_de_scalar': 2.0,  # Dynamic uncoupling (ascending vein, deflation)
    'tau_p_in': 2.0,  # Dynamic uncoupling (pial vein, inflation)
    'tau_p_de': 2.0,  # Dynamic uncoupling (pial vein, deflation)

    # BOLD signal model parameters (7T)
    'TE': 0.028,  # Echo time (s)
    'B0': 7.0,  # Magnetic field strength (Tesla)
    'gyro': 2 * np.pi * 42.6e6,  # Gyromagnetic constant
    'suscep': 0.264e-6,  # Susceptibility difference
    'Hct_v': 0.35,  # Hematocrit fraction (venules)
    'Hct_d': 0.38,  # Hematocrit fraction (ascending vein)
    'Hct_p': 0.41,  # Hematocrit fraction (pial vein)
    'rho_t': 0.89,  # Water proton density (tissue)
    'rho_tp': 0.95,  # Water proton density (tissue + CSF)
    'R2s_p': 90.0,  # Relaxation rate (pial vein)
    'R2s_t_scalar': 34.0, # Relaxation rate (tissue)
    'R2s_v_scalar': 80.0, # Relaxation rate (venules)
    'R2s_d_scalar': 85.0, # Relaxation rate (ascending vein)
    'r0v': 228.0, # Relaxation rate change (venules)
    'r0d': 232.0, # Relaxation rate change (ascending vein)
    'r0p': 236.0, # Relaxation rate change (pial vein)

    # Sten pyramidal NVC parameters
    'k_PLA': 1.0, # Rate of AA production from Ca2+
    'k_COX': 2.0, # Vmax for AA -> PGE2 conversion
    'Km_COX': 0.5, # Michaelis constant for COX saturation.
    'k_PGE2': 1.0, # k_PGE2 (float): Rate of PGE2 transport/degradation
    'sink_PGE2': 0.2, # sink_PGE2 (float): Elimination rate of PGE2 at the VSM
    'ky_PGE2': 1.5, # ky_PGE2 (float): Gain coupling PGE2 concentration
    'K_a': 10.0, # Arteriolar stiffness
    'stiffness_scale': 1.0,  # Scaling factor for arteriolar stiffness
    'k_vis_a': 2.0, # Viscoelastic time constant for the arteriole
    'V_a0': 1.0, # Baseline arteriolar volume
    'R_a0': 1.0 # Baseline arteriolar resistance
}


# ==============================================================================
# BASE PARAMETERS CLASS
# ==============================================================================

class Parameters(SimpleNamespace):
    """
    A SimpleNamespace subclass that acts as a container for model parameters.

    Provides a query method to create subsets of parameters for specific
    model components.
    """

    def query(self, required_params: Union[List[str], Set[str]]) -> 'Parameters':
        """
        Selects a subset of parameters and returns them in a new Parameters instance.

        Args:
            required_params (Union[List[str], Set[str]]): A list or set of
                parameter names required by a model component.

        Returns:
            Parameters: A new Parameters instance containing only the requested attributes.
        """
        subset_params = Parameters()

        for param_name in required_params:
            if hasattr(self, param_name):
                setattr(subset_params, param_name, getattr(self, param_name))
            else:
                warnings.warn(
                    f"Warning: Parameter '{param_name}' not found in the source "
                    f"Parameters object.",
                    UserWarning
                )
        return subset_params


# ==============================================================================
# LAYER-DEPENDENT PARAMETERS CLASS
# ==============================================================================

class LayerParameters(Parameters):
    """
    Calculates and stores ALL model parameters, including baseline values
    and layer-dependent arrays, based on the number of cortical layers (K).
    """

    def __init__(self, K: int, **kwargs):
        super().__init__()
        if not isinstance(K, int) or K <= 0:
            raise ValueError("K must be a positive integer.")
        self.K = K
        # Load base parameters
        for key, value in BASE_PARAMS.items():
            setattr(self, key, value)
        # Apply overrides
        for k, v in kwargs.items():
            setattr(self, k, v)
        # Execution
        self._calculate_geometry()
        self._calculate_baseline_physiology()
        self._expand_parameters_to_arrays()
        self._calculate_bold_signal_params()
        # Ensure overrides
        for k, v in kwargs.items():
            current = getattr(self, k)
            if np.isscalar(v) and current != v:
                print(f"Warning: Override for {k} was overwritten during calculation.")

    def _set_if_missing(self, name, value_func):
        """
        Helper: Only calculates and sets a parameter if it wasn't
        already provided (via kwargs).
        """
        if not hasattr(self, name):
            val = value_func() if callable(value_func) else value_func
            setattr(self, name, val)

    def _calculate_geometry(self):
        def default_dt():
            if self.K < 10:
                return 0.01
            elif self.K < 20:
                return 0.005
            else:
                return 0.001
        self._set_if_missing('dt', default_dt)
        def default_l():
            depths = np.linspace(0, 100, 2 * self.K + 1)
            return depths[1::2]
        self._set_if_missing('l', default_l)

    def _calculate_baseline_physiology(self):
        # Depth-specific CBV0 fractions
        def calc_x_v():
            if self.x_v_user is not None and len(self.x_v_user) == self.K:
                base = np.array(self.x_v_user)
            else:
                base = 10 + self.s_v * np.flip(self.l)
            return base / np.sum(base)
        self._set_if_missing('x_v', calc_x_v)

        def calc_x_d():
            if self.x_d_user is not None and len(self.x_d_user) == self.K:
                base = np.array(self.x_d_user)
            else:
                base = 10 + self.s_d * np.flip(self.l)
            return base / np.sum(base)
        self._set_if_missing('x_d', calc_x_d)

        # Baseline CBV
        w_d = 1 - self.w_v
        self._set_if_missing('V0v', lambda: self.V0t * self.w_v * self.x_v)
        self._set_if_missing('V0d', lambda: self.V0t * w_d * self.x_d)
        self._set_if_missing('V0p', lambda: self.V0t_p)

        # Baseline CBF
        self._set_if_missing('t0v', lambda: np.full(self.K, self.t0v_scalar))
        self._set_if_missing('F0v', lambda: self.V0v / self.t0v)
        self._set_if_missing('F0d', lambda: np.flip(np.cumsum(np.flip(self.F0v))))
        self._set_if_missing('F0p', lambda: self.F0d[0])

        # Transit times
        self._set_if_missing('t0d', lambda: self.V0d / self.F0d)
        self._set_if_missing('t0p', lambda: self.V0p / self.F0p)

    def _expand_parameters_to_arrays(self):
        params_dict = self.__dict__.copy()
        for key, value in params_dict.items():
            if key.endswith('_scalar'):
                array_name = key.replace('_scalar', '')
                if not hasattr(self, array_name) or getattr(self, array_name) is None:
                    setattr(self, array_name, np.full(self.K, value))
                else:
                    curr = getattr(self, array_name)
                    if hasattr(curr, '__len__') and len(curr) != self.K:
                        raise ValueError(f'Override for {array_name} has length {len(curr)}, expected {self.K}.')

        self._set_if_missing('C', lambda: np.eye(self.K))

    def _calculate_bold_signal_params(self):
        # Baseline CBV fractions
        self._set_if_missing('V0vq', lambda: self.V0v / 100 * self.K)
        self._set_if_missing('V0dq', lambda: self.V0d / 100 * self.K)
        self._set_if_missing('V0pq', lambda: self.V0p / 100 * self.K)

        # Frequencies and densities
        self.nu0v = self.suscep * self.gyro * self.Hct_v * self.B0
        self.nu0d = self.suscep * self.gyro * self.Hct_d * self.B0
        self.nu0p = self.suscep * self.gyro * self.Hct_p * self.B0

        self.rho_v = 0.95 - self.Hct_v * 0.22
        self.rho_d = 0.95 - self.Hct_d * 0.22
        self.rho_p = 0.95 - self.Hct_p * 0.22

        # Signal ratios
        self._set_if_missing('ep_v', lambda: (self.rho_v / self.rho_t) * np.exp(-self.TE * self.R2s_v) / np.exp(
            -self.TE * self.R2s_t))
        self._set_if_missing('ep_d', lambda: (self.rho_d / self.rho_t) * np.exp(-self.TE * self.R2s_d) / np.exp(
            -self.TE * self.R2s_t))
        self._set_if_missing('ep_p', lambda: (self.rho_p / self.rho_tp) * np.exp(-self.TE * self.R2s_p) / np.exp(
            -self.TE * np.mean(self.R2s_t)))

        # BOLD constants
        self._set_if_missing('H0',
                             lambda: 1. / (1 - self.V0vq - self.V0dq + self.ep_v * self.V0vq + self.ep_d * self.V0dq))
        self._set_if_missing('H0p', lambda: 1. / (1 - self.V0pq + self.ep_p * self.V0pq))

        self._set_if_missing('k1v', lambda: 4.3 * self.nu0v * self.E0v * self.TE)
        self._set_if_missing('k2v', lambda: self.ep_v * self.r0v * self.E0v * self.TE)
        self._set_if_missing('k3v', lambda: 1 - self.ep_v)

        self._set_if_missing('k1d', lambda: 4.3 * self.nu0d * self.E0d * self.TE)
        self._set_if_missing('k2d', lambda: self.ep_d * self.r0d * self.E0d * self.TE)
        self._set_if_missing('k3d', lambda: 1 - self.ep_d)

        self._set_if_missing('k1p', lambda: 4.3 * self.nu0p * self.E0p * self.TE)
        self._set_if_missing('k2p', lambda: self.ep_p * self.r0p * self.E0p * self.TE)
        self._set_if_missing('k3p', lambda: 1 - self.ep_p)

# ==============================================================================
# JAX-FRIENDLY PARAMETER CLASSES
# ==============================================================================
class StenNVCParams(NamedTuple):
    """
    JAX-friendly parameters for the Sten pyramidal NVC module.

    Attributes:
        dt (float): Integration time step.
        k_PLA (float): Rate of AA production from Ca2+
        k_COX (float): Vmax for AA -> PGE2 conversion
        Km_COX (float): Michaelis constant for COX saturation
        k_PGE2 (float): Rate of PGE2 transport/degradation
        sink_PGE2 (float): Elimination rate of PGE2 at the VSM
        ky_PGE2 (float): Gain coupling PGE2 concentration
        K_a (float): Arteriolar stiffness
        stiffness_scale (float) : Scaling factor for arteriolar stiffness
        k_vis_a (float): Viscoelastic time constant for the arteriole
        V_a0 (float): Baseline arteriolar volume
        R_a0 (float): Baseline arteriolar resistance
    """
    dt: float
    k_PLA: float
    k_COX: float
    Km_COX: float
    k_PGE2: float
    sink_PGE2: float
    ky_PGE2: float
    K_a: float
    stiffness_scale : float
    k_vis_a: float
    V_a0: float
    R_a0: float

class MicrovasculatureParams(NamedTuple):
    '''
    JAX-friendly NamedTuple for microvasculature (MV) parameters.

    Attributes:
        K (int): number of layers
        dt (float): time step
        alpha_v (jnp.ndarray): Grubb's exponent
        tau_v_in (float): Dynamic uncoupling, inflation
        tau_v_de (float): Dynamic uncoupling, deflation
        n (float | jnp.ndarray): CMRO2-CBF coupling
        E0v (jnp.ndarray): Baseline OEF
        V0v (jnp.ndarray): Baseline CBV
        F0v (jnp.ndarray): Baseline CBF
        t0v (jnp.ndarray): Baseline transit time
        V0vq (jnp.ndarray): Baseline CBV fraction
        k1v (jnp.ndarray): BOLD constant k1
        k2v (jnp.ndarray): BOLD constant k2
        k3v (jnp.ndarray): BOLD constant k3
    '''
    K: int
    dt: float
    # Physiology
    alpha_v: jnp.ndarray
    tau_v_in: float
    tau_v_de: float
    n: float # or array; keeping generic
    E0v: jnp.ndarray
    V0v: jnp.ndarray
    F0v: jnp.ndarray
    t0v: jnp.ndarray
    # BOLD constants specific to MV
    V0vq: jnp.ndarray
    k1v: jnp.ndarray
    k2v: jnp.ndarray
    k3v: jnp.ndarray

class AscendingVeinParams(NamedTuple):
    '''
    JAX-friendly NamedTuple for ascending vein (AV) parameters.
    Attributes:
        K (int): number of layers
        dt (float): time step
        alpha_d (jnp.ndarray): Grubb's exponent
        tau_d_in (float): Dynamic uncoupling, inflation
        tau_d_de (float): Dynamic uncoupling, deflation
        E0d (jnp.ndarray): Baseline OEF
        V0d (jnp.ndarray): Baseline CBV
        F0v (jnp.ndarray): Baseline inflow from MV
        F0d (jnp.ndarray): Baseline CBF
        t0d (jnp.ndarray): Baseline transit time
        V0dq (jnp.ndarray): Baseline CBV fraction
        k1d (jnp.ndarray): BOLD constant k1
        k2d (jnp.ndarray): BOLD constant k2
        k3d (jnp.ndarray): BOLD constant k3
    '''
    K: int
    dt: float
    # Physiology
    alpha_d: jnp.ndarray
    tau_d_in: float
    tau_d_de: float
    E0d: jnp.ndarray
    V0d: jnp.ndarray
    F0v: jnp.ndarray
    F0d: jnp.ndarray
    t0d: jnp.ndarray
    # BOLD constants specific to AV
    V0dq: jnp.ndarray
    k1d: jnp.ndarray
    k2d: jnp.ndarray
    k3d: jnp.ndarray

class PialVeinParams(NamedTuple):
    '''
    JAX-friendly NamedTuple for pial vein (PV) parameters.
    Attributes:
        dt (float): time step
        alpha_p (float): Grubb's exponent
        tau_p_in (float): Dynamic uncoupling, inflation
        tau_p_de (float): Dynamic uncoupling, deflation
        V0p (float): Baseline CBV
        F0p (float): Baseline CBF
        t0p (float): Baseline transit time
        V0pq (float): Baseline CBV fraction
        k1p (float): BOLD constant k1
        k2p (float): BOLD constant k2
        k3p (float): BOLD constant k3
        H0p (float): Scaling factor for pial LBR
    '''
    dt: float
    # Physiology
    alpha_p: float
    tau_p_in: float
    tau_p_de: float
    V0p: float
    F0p: float
    t0p: float
    # BOLD constants specific to PV
    V0pq: float
    k1p: float
    k2p: float
    k3p: float
    H0p: float # Specific to Pial LBR equation

class LBRGlobalParams(NamedTuple):
    '''
    JAX-friendly NamedTuple for global LBR model parameters.
    Attributes:
        K (int): number of layers
        T (float): Total simulation duration
        dt (float): time step
        H0 (jnp.ndarray): Global scaling factor for laminar BOLD
        l (jnp.ndarray): Cortical depth values
    '''
    K: int
    T: float
    dt: float
    H0: jnp.ndarray # global scaling factor
    # Geometry
    l: jnp.ndarray # depths

# ==============================================================================
# FUNCTIONS FOR CREATING JAX-FRIENDLY NAMED TUPLES
# ==============================================================================
def _extract_matching_params(source_obj, target_cls):
    """
    Introspects the target NamedTuple class, finds matching attributes
    in the source object, converts them to JAX arrays, and returns
    an instance of the target class.
    """
    param_dict = {}
    required_fields = target_cls._fields

    for field in required_fields:
        if hasattr(source_obj, field):
            val = getattr(source_obj, field)
            if isinstance(val, (np.ndarray, list)):
                val = jnp.array(val)
            if val is None:
                K = getattr(source_obj, 'K', 1)
                val = jnp.zeros((K, K))
            param_dict[field] = val
        else:
            raise AttributeError(f"Missing required parameter '{field}' in LayerParameters.")

    return target_cls(**param_dict)


def create_mcbr_params(K: int, **kwargs):
    """
    Master factory function.
    Runs the standard Python initialization ONCE, then automatically
    converts everything to JAX NamedTuples.

    Args:
        K (int): number of layers
        **kwargs (dict): custom LayerParameters parameters

    Returns:
        tuple: (neuro_params, mv_params, av_params, pv_params, global_params)
    """
    p_python = LayerParameters(K, **kwargs)
    nvc_params = _extract_matching_params(p_python, StenNVCParams)
    mv_params = _extract_matching_params(p_python, MicrovasculatureParams)
    av_params = _extract_matching_params(p_python, AscendingVeinParams)
    pv_params = _extract_matching_params(p_python, PialVeinParams)
    global_params = _extract_matching_params(p_python, LBRGlobalParams)

    return nvc_params, mv_params, av_params, pv_params, global_params