import numpy as np

from pandas.plotting import register_matplotlib_converters
register_matplotlib_converters()

# -----------------------------------------------------------------------------
from omegalpes.energy.units.production_units import SeveralProductionUnit
from omegalpes.general.optimisation.elements import Objective

from omegalpes.energy.units.consumption_units import VariableConsumptionUnit, FixedConsumptionUnit
from omegalpes.energy.units.production_units import FixedProductionUnit, VariableProductionUnit
from omegalpes.energy.energy_types import elec, thermal
from omegalpes.general.optimisation.elements import TechnicalConstraint, DefinitionDynamicConstraint, Quantity
from omegalpes.energy.units.conversion_units import ConversionUnit, HeatPump
from pulp import LpBinary, LpInteger, LpContinuous

from omegalpes.energy.units.energy_units import VariableEnergyUnit
from omegalpes.energy.units.storage_units import StorageUnit
from omegalpes.energy.energy_nodes import EnergyNode
from omegalpes.general.optimisation.elements import *
from omegalpes.general.optimisation.model import OptimisationModel
from omegalpes.general.time import TimeUnit
from pulp import LpStatus, GUROBI_CMD, GUROBI, PULP_CBC_CMD


def disable_binary(unit):
    """Remove unnecessary on/off binary u[t] and its linking constraints
    from a VariableEnergyUnit before model.add_nodes().

    Works on both standard PyPI omegalpes and custom forks without needing a
    non-standard ``binary=False`` constructor argument. Safe whenever
    p_min == 0 (or power is already fixed/defined by another equality
    constraint) and no start_up/min_time_on/availability_hours constraint
    references ``u``.
    """
    for attr in ("u", "on_off_max", "on_off_min"):
        if hasattr(unit, attr):
            delattr(unit, attr)
    return unit


def disable_binaries(*units):
    """Apply disable_binary to multiple units (including ConversionUnits/HeatPumps)."""
    for unit in units:
        if hasattr(unit, "elec_consumption_unit"):
            disable_binary(unit.elec_consumption_unit)
        if hasattr(unit, "thermal_production_unit"):
            disable_binary(unit.thermal_production_unit)
        if hasattr(unit, "thermal_consumption_unit"):
            disable_binary(unit.thermal_consumption_unit)
        if hasattr(unit, "u") and not isinstance(unit, StorageUnit):
            disable_binary(unit)


class ShiftableEnergyUnit(VariableEnergyUnit):
    """
    Fast EnergyUnit with shiftable power profile.

    Speedups over units.ShiftableEnergyUnit (mathematically identical):
    1. Compatible with standard PyPI omegalpes: uses disable_binary() instead
       of a forked ``binary=False`` parameter on VariableEnergyUnit.
    2. Optional ``available_start_up`` (0/1 list of length time.LEN): when
       provided, only admissible start indices ``tau`` where
       ``available_start_up[tau] == 1`` and ``tau <= time.LEN - len(power_values)``
       are included in ``def_{t}_p``, eliminating >99% of dead zero terms.
    3. Uses ``lpSum([...])`` instead of quadratic ``+``-chaining in ``def_{t}_p``.
    4. Fixes both the off-by-one bug (``time.LEN - len(power_values) + 1``) and
       enables ``set_no_overshoot``.
    """

    def __init__(self, time, name: str, flow_direction, power_values: list,
                 mandatory=True, co2_out=None, starting_cost=None,
                 operating_cost=None, energy_type=None, binary=False,
                 available_start_up=None, verbose=True):
        # Crop leading/trailing zeros
        while power_values[0] == 0:
            power_values = power_values[1:]
        while power_values[-1] == 0:
            power_values = power_values[:-1]

        # Works if all values are strictly positive
        epsilon = 0.00001 * min(p > 0 for p in power_values)
        power_profile = [max(epsilon, p) for p in power_values]

        e_max = sum(power_profile) * time.DT
        if verbose:
            print(f"emax : {e_max}")
        e_min = e_max if mandatory else 0

        p_min = min(power_profile)
        p_max = max(power_profile)

        # Call standard VariableEnergyUnit without custom binary kwarg for PyPI compatibility
        VariableEnergyUnit.__init__(
            self, time, name=name,
            flow_direction=flow_direction,
            p_min=p_min, p_max=p_max, e_min=e_min,
            e_max=e_max, starting_cost=starting_cost,
            operating_cost=operating_cost,
            min_time_on=None, min_time_off=None,
            max_ramp_up=None, max_ramp_down=None,
            co2_out=co2_out, availability_hours=None,
            energy_type=energy_type,
            verbose=verbose,
            no_warn=True,
        )

        if not binary:
            disable_binary(self)

        L = len(power_values)
        max_start = time.LEN - L  # inclusive last valid start index

        if available_start_up is not None:
            if len(available_start_up) != time.LEN:
                raise ValueError(
                    f"{name}: 'available_start_up' must have {time.LEN} entries, got {len(available_start_up)}"
                )
            valid_starts = [tau for tau in range(0, max_start + 1) if available_start_up[tau]]
            forbidden_starts = [tau for tau in range(0, time.LEN) if tau not in valid_starts]
        else:
            valid_starts = list(range(0, max_start + 1))
            forbidden_starts = list(range(max_start + 1, time.LEN))

        # Keep start_up indexed 0..time.LEN-1 so external constraints like
        # defined_start_up (referencing start_up[t]) stay 100% compatible,
        # OR use sparse dict over valid_starts when available_start_up is given.
        if available_start_up is not None:
            # Compact list Quantity: only creates len(valid_starts) LpBinary variables!
            self.valid_starts = valid_starts
            self.start_up_map = {tau: idx for idx, tau in enumerate(valid_starts)}
            self.start_up = Quantity(
                name='start_up',
                description='The EnergyUnit is starting :1 or not :0',
                vtype=LpBinary,
                vlen=len(valid_starts),
                parent=self,
            )
            self.set_one_Startup = TechnicalConstraint(
                name="onestartup_constraint",
                exp=f"lpSum({self.name}_start_up[i] for i in range({len(valid_starts)})) == 1",
                description="ensures that the profile starts exactly once on an admissible slot",
                parent=self,
            )
        else:
            Slen = time.LEN
            self.valid_starts = valid_starts
            self.start_up_map = {tau: tau for tau in valid_starts}
            self.start_up = Quantity(
                name='start_up',
                description='The EnergyUnit is starting :1 or not :0',
                vtype=LpBinary, vlen=Slen, parent=self,
            )
            self.set_no_overshoot = TechnicalConstraint(
                name="no_overshoot_constraint",
                exp="lpSum({0}_start_up[t] for t in range({1}-{2}+1,{1}, 1) ) == 0".format(
                    self.name, time.LEN, L
                ),
                description="ensures that the profile does not overshoot the horizon",
                parent=self,
            )
            self.set_one_Startup = TechnicalConstraint(
                name="onestartup_constraint",
                exp="lpSum({0}_start_up[t] for t in range(0, {1}-{2}+1, 1) ) == 1".format(
                    self.name, time.LEN, L
                ),
                description="ensures that the profile starts only once in the horizon",
                parent=self,
            )

        self.power_values = Quantity(
            name='power_values', opt=False, value=power_values, parent=self
        )

        # Build def_{t}_p using O(k) lpSum([...]) and only over valid_starts
        for t in time.I:
            cst_name = f'def_{t}_p'
            rhs_terms = [
                f"{self.name}_power_values[{t - tau}] * {self.name}_start_up[{self.start_up_map[tau]}]"
                for tau in valid_starts
                if 0 <= t - tau < L
            ]
            if not rhs_terms:
                exp = f"{self.name}_p[{t}] == 0"
            elif len(rhs_terms) == 1:
                exp = f"{self.name}_p[{t}] == {rhs_terms[0]}"
            else:
                exp = f"{self.name}_p[{t}] == lpSum([{', '.join(rhs_terms)}])"
            cst = TechnicalConstraint(name=cst_name, exp=exp, parent=self)
            setattr(self, cst_name, cst)


class ShiftableConsumptionUnit(ShiftableEnergyUnit, VariableConsumptionUnit):
    """Consumption unit with fast shiftable consumption profile."""

    def __init__(self, time, name: str, power_values, mandatory=True,
                 co2_out=None, starting_cost=None, operating_cost=None, binary=False,
                 energy_type=None, available_start_up=None, verbose=True):
        VariableConsumptionUnit.__init__(self, time=time, name=name, verbose=verbose)
        if not binary:
            disable_binary(self)

        ShiftableEnergyUnit.__init__(
            self, time, name=name,
            flow_direction='in',
            power_values=power_values,
            mandatory=mandatory, co2_out=co2_out,
            starting_cost=starting_cost,
            operating_cost=operating_cost, binary=binary,
            energy_type=energy_type,
            available_start_up=available_start_up,
            verbose=False,
        )


class PhotovoltaicUnit(SeveralProductionUnit):
    """PV production unit with a fixed generation profile scaled by capacity."""

    def __init__(self, time, name, profile,
                 co2_out=None, rr_energy=True, energy_type=None,
                 acq_cost_per_kw=None, co2_cost_per_kw=None,
                 p_min=0, p_max=1e5, nb_unit_min=0, nb_unit_max=None, imaginary=True,
                 binary=False, verbose=True, no_warn=True):
        super().__init__(
            time=time, name=name, fixed_prod=profile,
            p_min=p_min, p_max=p_max, imaginary=imaginary,
            nb_unit_min=nb_unit_min, nb_unit_max=nb_unit_max,
            co2_out=co2_out, particle_emission=None,
            starting_cost=None, operating_cost=None,
            max_ramp_up=None, max_ramp_down=None, energy_type=energy_type,
            rr_energy=rr_energy,
            verbose=verbose, no_warn=no_warn,
        )
        if not binary:
            disable_binary(self)
        self.acquisition_cost = acq_cost_per_kw
        self.co2_capex = co2_cost_per_kw

    def minimize_acquisition_cost(self, weight=1, pareto=False):
        if self.acquisition_cost is None:
            raise ValueError("No acquisition_cost defined for unit {}".format(self.name))
        expr = f"{self.name}_nb_unit * {self.acquisition_cost}"
        self.minimize_acq_cost = Objective(
            name='min_acq_cost', exp=expr, weight=weight, pareto=pareto, parent=self
        )

    def minimize_co2capex(self, weight=1, pareto=False):
        if self.co2_capex is None:
            raise ValueError("No co2_capex defined for unit {}".format(self.name))
        expr = f"{self.name}_nb_unit * {self.co2_capex}"
        self.minimize_co2capex = Objective(
            name='min_co2capex', exp=expr, weight=weight, pareto=pareto, parent=self
        )


class ElectricalToThermalConversionUnit(ConversionUnit):
    """Electrical-to-thermal conversion unit using fast ShiftableConsumptionUnit & disable_binary."""

    def __init__(self, time, name, pmin_in_elec=0, pmax_in_elec=1e+5,
                 p_in_elec=None, pmin_out_therm=0, pmax_out_therm=1e+5,
                 shiftable=False, binary_elec=False, binary_therm=False,
                 available_start_up=None, p_out_therm=None, elec_to_therm_ratio=1,
                 e_in_max=None, e_in_min=None, verbose=True):

        if p_out_therm is None:
            self.thermal_production_unit = VariableProductionUnit(
                time, name + '_therm_prod', energy_type='Thermal',
                p_min=pmin_out_therm, p_max=pmax_out_therm,
                verbose=verbose,
            )
            if not binary_therm:
                disable_binary(self.thermal_production_unit)
        else:
            self.thermal_production_unit = FixedProductionUnit(
                time, name + '_therm_prod', energy_type='Thermal',
                p=p_out_therm, verbose=verbose,
            )

        if p_in_elec is None and not shiftable:
            self.elec_consumption_unit = VariableConsumptionUnit(
                time, name + '_elec_cons', p_min=pmin_in_elec,
                p_max=pmax_in_elec, energy_type='Electrical', e_max=e_in_max,
                e_min=e_in_min, verbose=verbose,
            )
            if not binary_elec:
                disable_binary(self.elec_consumption_unit)
        elif p_in_elec is not None and shiftable:
            self.elec_consumption_unit = ShiftableConsumptionUnit(
                time=time, name=name + '_elec_cons', power_values=p_in_elec,
                binary=binary_elec, available_start_up=available_start_up,
                energy_type='Electrical', mandatory=True, verbose=verbose,
            )
        else:
            self.elec_consumption_unit = FixedConsumptionUnit(
                time, name + '_elec_cons', p=p_in_elec,
                energy_type='Electrical', verbose=verbose,
            )

        ConversionUnit.__init__(
            self, time, name,
            prod_units=[self.thermal_production_unit],
            cons_units=[self.elec_consumption_unit],
        )

        if isinstance(elec_to_therm_ratio, (int, float)):
            if elec_to_therm_ratio <= 1:
                self.conversion = DefinitionDynamicConstraint(
                    exp_t='{0}_p[t] == {1} * {2}_p[t]'.format(
                        self.thermal_production_unit.name,
                        elec_to_therm_ratio,
                        self.elec_consumption_unit.name,
                    ),
                    t_range='for t in time.I', name='conversion', parent=self,
                )
            else:
                raise ValueError('The elec_to_therm_ratio should be lower than 1')
        elif isinstance(elec_to_therm_ratio, list):
            if len(elec_to_therm_ratio) == self.time.LEN:
                if all(e <= 1 for e in elec_to_therm_ratio):
                    self.conversion = DefinitionDynamicConstraint(
                        exp_t='{0}_p[t] == {1}[t] * {2}_p[t]'.format(
                            self.thermal_production_unit.name,
                            elec_to_therm_ratio,
                            self.elec_consumption_unit.name,
                        ),
                        t_range='for t in time.I', name='conversion', parent=self,
                    )
                else:
                    raise ValueError('The elec_to_therm_ratio values should be lower than 1')
            else:
                raise IndexError('The length of elec_to_therm_ratio must equal time.LEN')
        elif isinstance(elec_to_therm_ratio, dict):
            if len(elec_to_therm_ratio) == self.time.LEN:
                if all(e <= 1 for e in elec_to_therm_ratio.values()):
                    self.conversion = DefinitionDynamicConstraint(
                        exp_t='{0}_p[t] == {1}[t] * {2}_p[t]'.format(
                            self.thermal_production_unit.name,
                            elec_to_therm_ratio,
                            self.elec_consumption_unit.name,
                        ),
                        t_range='for t in time.I', name='conversion', parent=self,
                    )
                else:
                    raise ValueError('The elec_to_therm_ratio values should be lower than 1')
            else:
                raise IndexError('The length of elec_to_therm_ratio must equal time.LEN')
        else:
            raise TypeError('Electricity to thermal ratio should be a scalar, list, or dict!')
