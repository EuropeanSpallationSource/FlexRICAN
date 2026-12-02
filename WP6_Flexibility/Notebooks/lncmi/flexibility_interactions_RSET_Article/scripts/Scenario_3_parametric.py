
from units_fast import *
from tools import *


def scenario_parametric(df=None, capacity_kwh=0.0, weight=1, cop=3, copper_coeeff=0.045, elec_therm_ratio=0.85):
    """
    Evaluate French Scenario 3 (OPHR) with fixed optimized magnet consumption
    profile (Consumption_S3) and a fixed thermal buffer capacity (capacity_kwh).
    """
    temp = df.copy()

    for col in temp.columns:
        if "MW" in col:
            temp[f"{col.split('[')[0]}[kW]"] = temp[col] * 1000

    time = TimeUnit(start="2023-01-01 00:00", periods=len(temp), dt=1)
    temp["valorize"] = 0
    temp.loc[temp["Heat_demand[kW]"] > 0.0001, "valorize"] = 1
    valo = temp["valorize"].tolist()

    elec_node = EnergyNode(time=time, name="elec_node", energy_type=elec)
    heat_node_1 = EnergyNode(time=time, name="heat_node_1", energy_type=thermal)
    heat_node_2 = EnergyNode(time=time, name="heat_node_2", energy_type=thermal)
    model = OptimisationModel(name="flex_potential_3_parametric", time=time, verbose=False)

    # Fixed optimized magnet consumption profile from Scenario 3 (kW)
    mag_cons_kw = temp["Consumption_S3"].tolist()
    magnets = ElectricalToThermalConversionUnit(
        time=time,
        name="magnets_fixed",
        elec_to_therm_ratio=elec_therm_ratio,
        p_in_elec=mag_cons_kw,
        shiftable=False,
        binary_elec=False,
        binary_therm=False,
        verbose=False,
    )

    # Fixed surplus electrical consumption due to 20 C -> 30 C heat recovery
    surplus_elec_kw = [copper_coeeff * p * v for p, v in zip(mag_cons_kw, valo)]
    surplus_consumption = ElectricalToThermalConversionUnit(
        time=time,
        name="surplus_consumption",
        elec_to_therm_ratio=elec_therm_ratio,
        p_in_elec=surplus_elec_kw,
        shiftable=False,
        binary_elec=False,
        binary_therm=False,
        verbose=False,
    )

    grid_imp = VariableProductionUnit(
        time=time, name="grid_imp", energy_type=elec,
        co2_out=temp["Taux de Co2"].tolist(), verbose=False,
    )
    grid_exp = VariableConsumptionUnit(
        time=time, name="grid_exp", energy_type=elec,
        co2_out=(0.5 * temp["Taux de Co2"]).tolist(), verbose=False,
    )

    district_heat = VariableProductionUnit(
        time=time, name="district_heat", p_min=0, p_max=1e9,
        co2_out=temp["cciag_co2"].tolist(), operating_cost=100,
        energy_type=thermal, e_max=None, verbose=False,
    )

    heat_dissipation = VariableConsumptionUnit(
        time=time, name="heat_dissipation", p_max=1e9,
        energy_type=thermal, e_max=None, verbose=False,
    )

    cnrs_heat = FixedConsumptionUnit(
        time=time, name="CNRS_heat", p=temp["Heat_demand[kW]"].tolist(),
        energy_type=thermal, verbose=False,
    )

    heat_pump = HeatPump(time=time, name="heat_pump", cop=cop)
    heat_pump.thermal_production_unit._add_co2_emissions(co2_out=0)

    exp = " + heat_pump_therm_prod_p[t] <= CNRS_heat_p[t]"
    cst = DefinitionDynamicConstraint(name="heat_pump_valorize", t_range="for t in time.I", exp_t=exp, parent=None)
    setattr(heat_pump, "heat_pump_valorize", cst)

    disable_binaries(grid_imp, grid_exp, district_heat, heat_dissipation, heat_pump)

    elec_node.connect_units(
        grid_imp,
        grid_exp,
        magnets.elec_consumption_unit,
        surplus_consumption.elec_consumption_unit,
        heat_pump.elec_consumption_unit,
    )

    if capacity_kwh > 0:
        buffer = StorageUnit(
            time=time,
            name="heat_storage",
            capacity=float(capacity_kwh),
            energy_type=thermal,
            ef_is_e0=True,
        )
        buffer.charge._add_co2_emissions(co2_out=0)
        buffer.discharge._add_co2_emissions(co2_out=0)
        heat_node_1.connect_units(
            magnets.thermal_production_unit,
            surplus_consumption.thermal_production_unit,
            heat_dissipation,
            heat_pump.thermal_consumption_unit,
            buffer,
        )
    else:
        buffer = None
        heat_node_1.connect_units(
            magnets.thermal_production_unit,
            surplus_consumption.thermal_production_unit,
            heat_dissipation,
            heat_pump.thermal_consumption_unit,
        )

    heat_node_2.connect_units(cnrs_heat, district_heat, heat_pump.thermal_production_unit)
    heat_node_2.export_to_node(heat_node_1, export_max=0)
    heat_node_1.export_to_node(heat_node_2, export_max=0)

    grid_imp.minimize_co2_emissions(weight=weight, pareto=False)
    district_heat.minimize_co2_emissions(weight=weight, pareto=False)
    if buffer is not None:
        buffer.discharge.minimize_co2_emissions(weight=weight)
    heat_pump.thermal_production_unit.minimize_co2_emissions(weight=weight)

    model.add_nodes(elec_node, heat_node_1, heat_node_2)

    t0 = tm.time()
    model.solve_and_update(solver=GUROBI_CMD(options=[("MIPGap", 1e-3), ("MIPFocus", 1)]))
    solve_time = tm.time() - t0

    # stats = get_lp_stats(model, solve_time=solve_time)

    # Embodied CO2 of thermal storage normalized to study horizon (gCO2 -> tCO2)
    n_days = len(df.resample("1D").mean())
    lca_years = 30
    gwp = (2204 / 1350) * 1000  # gCO2/kWh
    gwp_storage = (gwp / lca_years) * (n_days / 365)  # gCO2/kWh over study horizon

    elec_co2_t = sum(grid_imp.co2_emissions.get_value()) / 1e6
    dh_co2_t = sum(district_heat.co2_emissions.get_value()) / 1e6
    storage_embodied_co2_t = (capacity_kwh * gwp_storage) / 1e6
    total_co2_t = elec_co2_t + dh_co2_t + storage_embodied_co2_t

    hp_th_mwh = sum(heat_pump.thermal_production_unit.p.get_value()) / 1e3
    dh_th_mwh = sum(district_heat.p.get_value()) / 1e3
    heat_dem_mwh = temp["Heat_demand[kW]"].sum() / 1e3
    heat_ssr_pct = (hp_th_mwh / heat_dem_mwh * 100) if heat_dem_mwh > 0 else 0.0

    # Reference emissions (for gain %)
    ref_elec_co2_t = (df["Electricity_Consumption[MW]"] * df["Taux de Co2"] * 1000).sum() / 1e6
    ref_dh_co2_t = (df["Heat_demand[MW]"] * df["cciag_co2"] * 1000).sum() / 1e6
    ref_total_co2_t = ref_elec_co2_t + ref_dh_co2_t
    gain_pct = (1 - total_co2_t / ref_total_co2_t) * 100

    return {
        "Buffer_Capacity[MWh]": round(capacity_kwh / 1e3, 4),
        "Buffer_Capacity[kWh]": round(capacity_kwh, 2),
        "Elec_CO2[tCO2eq]": round(elec_co2_t, 4),
        "District_Heat_CO2[tCO2eq]": round(dh_co2_t, 4),
        "Storage_Embodied_CO2[tCO2eq]": round(storage_embodied_co2_t, 4),
        "Total_CO2[tCO2eq]": round(total_co2_t, 4),
        "Reference_CO2[tCO2eq]": round(ref_total_co2_t, 4),
        "Gain[%]": round(gain_pct, 2),
        "Heat_Pump_Supply[MWh]": round(hp_th_mwh, 2),
        "District_Heat_Supply[MWh]": round(dh_th_mwh, 2),
        "Heat_Self_Sufficiency[%]": round(heat_ssr_pct, 2),
        "Status": stats["status"],
        "Solve_Time[s]": round(solve_time, 2),
    }


if __name__ == "__main__":
    file = "LNCMI/flexibility_study/data/France_results.csv"
    try:
        df = pd.read_csv(file, sep=",", decimal=".", index_col="datetime", parse_dates=True)
    except Exception:
        file = "./data/France_results.csv"
        df = pd.read_csv(file, sep=",", decimal=".", index_col="datetime", parse_dates=True)

    print(f"Data loaded from {file}, Starting Parametric Study for Scenario 3 (France)")

    max_cap_kwh = float(df["Buffer_Cap_S3_KWp"].mean())
    step_kwh = 5000.0  # 5 MWh increments
    large_step = 15000.0
    capacities_kwh = [c for c in np.concatenate([ [0.0],  np.arange(5000.0, large_step, step_kwh/10),   np.arange(large_step, max_cap_kwh, step_kwh),  ])
]
    if not capacities_kwh or abs(capacities_kwh[-1] - max_cap_kwh) > 1e-3:
        capacities_kwh.append(max_cap_kwh)

    print(f"Sweeping buffer capacity from 0 MWh to {max_cap_kwh / 1e3:.2f} MWh in 5 MWh steps ({len(capacities_kwh)} runs)")

    results = []
    for cap in capacities_kwh:
        print(f"\n--- Solving for Buffer Capacity = {cap / 1e3:.2f} MWh ---")
        res = scenario_parametric(df, capacity_kwh=cap, weight=1)
        print(f"    Total CO2 = {res['Total_CO2[tCO2eq]']:.2f} tCO2eq | Gain = {res['Gain[%]']:.2f}% | Heat SSR = {res['Heat_Self_Sufficiency[%]']:.1f}% | Status = {res['Status']}")
        results.append(res)

    out_df = pd.DataFrame(results)
    out_file = "./data/results_france_parametric.csv"
    out_df.to_csv(out_file, sep=",", decimal=".", index=False)
    print(f"\nParametric study completed, results saved to {out_file}")
